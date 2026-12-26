using System;
using System.Collections.Concurrent;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("EngineCurrentGlobalState")]
public sealed class PersistentCacheOwnershipTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Invalidation_RetiresThePriorOwnerAndRecoversFromFailedUpload(bool failUpload)
    {
        var backend = new TrackingBackend();
        using var direct = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(direct);
        float[] values = { 1, 2, 3 };
        using var tensor = new Tensor<float>(values, new[] { 3 });
        engine.RegisterResidentParamBuffer(tensor);
        MockGpuBuffer original = Assert.IsType<MockGpuBuffer>(tensor.TryGetGpuBuffer());
        values[0] = 10;
        backend.FailAllocation = failUpload;

        engine.InvalidatePersistentTensor(tensor);

        Assert.Equal(0, original.DisposeCount);
        Assert.Equal(failUpload ? 0 : 1, engine.CachedTensorCount);
        backend.FailAllocation = false;
        engine.RegisterResidentParamBuffer(tensor);
        MockGpuBuffer current = Assert.IsType<MockGpuBuffer>(tensor.TryGetGpuBuffer());
        Assert.NotSame(original, current);
        Assert.Equal(new float[] { 10, 2, 3 }, current.Data);
        Assert.Equal(1, original.DisposeCount);
        Assert.Equal(0, current.DisposeCount);

        engine.Dispose();
        Assert.All(backend.Allocations, buffer => Assert.Equal(1, buffer.DisposeCount));
    }

    /// <summary>
    /// The weight cache serves every model on the engine. An op of another thread that took a weight's buffer and has not
    /// launched yet must still find it alive when one model's weight update empties the cache; it then ran on address 0,
    /// which loses the device for the whole process (CUDA error 700).
    /// </summary>
    [Theory]
    [InlineData("invalidate all")]
    [InlineData("drop all")]
    [InlineData("replace")]
    public async Task ReleasedWeightBuffer_StaysAliveForAnOpAlreadyRunningOnAnotherThread(string release)
    {
        var backend = new TrackingBackend();
        using var direct = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(direct);
        using var tensor = new Tensor<float>(new float[] { 1, 2, 3 }, new[] { 3 });
        engine.RegisterResidentParamBuffer(tensor);
        MockGpuBuffer original = Assert.IsType<MockGpuBuffer>(tensor.TryGetGpuBuffer());

        void Release()
        {
            if (release == "invalidate all") engine.InvalidateAllWeightCaches();
            else if (release == "drop all") engine.DropAllWeightCaches();
            else
            {
                engine.InvalidatePersistentTensor(tensor);
                engine.RegisterResidentParamBuffer(tensor);
            }
        }

        using var running = new System.Threading.ManualResetEventSlim();
        using var end = new System.Threading.ManualResetEventSlim();
        var op = Task.Run(() =>
        {
            using var lease = engine.EnterGpuOp();
            running.Set();
            Assert.True(end.Wait(TimeSpan.FromSeconds(30)));
        });
        try
        {
            Assert.True(running.Wait(TimeSpan.FromSeconds(30)));
            Release();
            Assert.Equal(0, original.DisposeCount);
        }
        finally { end.Set(); }
        await op;

        Release();   // no op can use it any more
        Assert.Equal(1, original.DisposeCount);
    }

    /// <summary>
    /// The cache is emptied by one model while an optimizer step of another updates a weight in its cached buffer: the
    /// buffer then holds the only current values, so it must stay, and the update must reach the host.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public async Task WeightUpdatedInABufferTheCacheLetGo_KeepsTheUpdate(bool flatStorage, bool uploadedAgain)
    {
        var backend = new TrackingBackend();
        using var direct = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(direct);
        var values = new float[] { 1, 2, 3, 4 };
        using var whole = new Tensor<float>(values, new[] { 4 });
        engine.RegisterResidentParamBuffer(whole);
        MockGpuBuffer original = Assert.IsType<MockGpuBuffer>(whole.TryGetGpuBuffer());
        using var weight = flatStorage ? whole.Slice(0, 2, 4) : whole;
        float[] expected = flatStorage ? new float[] { 7, 8 } : new float[] { 5, 6, 7, 8 };
        MockGpuBuffer current = original;

        using (engine.EnterGpuOp())
        {
            await Task.Run(() =>
            {
                engine.InvalidateAllWeightCaches();
                if (uploadedAgain) engine.RegisterResidentParamBuffer(whole);
            }).ConfigureAwait(true);
            if (uploadedAgain && flatStorage) current = Assert.IsType<MockGpuBuffer>(whole.TryGetGpuBuffer());
            new float[] { 5, 6, 7, 8 }.CopyTo(original.Data, 0);   // the step's kernel
            engine.CommitParameterUpdatedOnDevice(weight, original, backend, null);
        }
        engine.InvalidateAllWeightCaches();   // as every model does after its step

        Assert.Equal(0, current.DisposeCount);
        Assert.Equal(expected, weight.ToArray());
        // The other parameters of the array keep the values that were uploaded again.
        if (uploadedAgain && flatStorage) Assert.Equal(new float[] { 1, 2, 7, 8 }, current.Data);
    }

    [Fact]
    public async Task ConcurrentInvalidations_RetireEveryReplacedAllocationExactlyOnce()
    {
        var backend = new TrackingBackend();
        using var direct = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(direct);
        using var tensor = new Tensor<float>(new float[] { 1, 2, 3 }, new[] { 3 });
        engine.RegisterResidentParamBuffer(tensor);

        Task completion = Task.WhenAll(Enumerable.Range(0, 8)
            .Select(_ => Task.Run(() => engine.InvalidatePersistentTensor(tensor))));
        Assert.Same(completion, await Task.WhenAny(completion, Task.Delay(TimeSpan.FromSeconds(30))));
        await completion;
        Assert.Equal(9, backend.Allocations.Count);
        Assert.Equal(1, engine.CachedTensorCount);
        engine.RegisterResidentParamBuffer(tensor);
        MockGpuBuffer current = Assert.IsType<MockGpuBuffer>(tensor.TryGetGpuBuffer());
        Assert.Equal(new float[] { 1, 2, 3 }, current.Data);
        Assert.Single(backend.Allocations, buffer => buffer.DisposeCount == 0);
        Assert.Equal(0, current.DisposeCount);

        engine.Dispose();
        Assert.All(backend.Allocations, buffer => Assert.Equal(1, buffer.DisposeCount));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Invalidation_RemovesStaleCacheWhenUploadSynchronizationAndCleanupFail(bool failDisposal)
    {
        var backend = new TrackingBackend();
        using var direct = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(direct);
        float[] values = { 1, 2, 3 };
        using var tensor = new Tensor<float>(values, new[] { 3 });
        engine.RegisterResidentParamBuffer(tensor);
        MockGpuBuffer original = Assert.IsType<MockGpuBuffer>(tensor.TryGetGpuBuffer());
        values[0] = 10;
        backend.FailSynchronization = true;
        backend.FailBufferDisposal = failDisposal;

        if (failDisposal)
            Assert.Throws<IOException>(() => engine.InvalidatePersistentTensor(tensor));
        else
            engine.InvalidatePersistentTensor(tensor);

        Assert.Equal(0, engine.CachedTensorCount);
        Assert.Equal(0, original.DisposeCount);
        backend.FailSynchronization = false;
        backend.FailBufferDisposal = false;
        engine.RegisterResidentParamBuffer(tensor);
        MockGpuBuffer current = Assert.IsType<MockGpuBuffer>(tensor.TryGetGpuBuffer());
        Assert.NotSame(original, current);
        Assert.Equal(new float[] { 10, 2, 3 }, current.Data);
        engine.Dispose();
        Assert.All(backend.Allocations, buffer => Assert.Equal(1, buffer.DisposeCount));
    }

    private sealed class ThrowingDisposalBuffer : IGpuBuffer
    {
        private readonly MockGpuBuffer _inner;
        internal ThrowingDisposalBuffer(MockGpuBuffer inner) => _inner = inner;
        public AiDotNet.Tensors.Engines.DirectGpu.GpuElementType ElementType => AiDotNet.Tensors.Engines.DirectGpu.GpuElementType.Float32;
        public int Size => _inner.Size;
        public long SizeInBytes => _inner.SizeInBytes;
        public IntPtr Handle => _inner.Handle;
        public void Dispose()
        {
            _inner.Dispose();
            throw new IOException("Injected device cleanup failure.");
        }
    }

    private sealed class TrackingBackend : DelegatingGpuBackend
    {
        internal ConcurrentBag<MockGpuBuffer> Allocations { get; } = new();
        internal bool FailAllocation { get; set; }
        internal bool FailSynchronization { get; set; }
        internal bool FailBufferDisposal { get; set; }

        internal TrackingBackend() : base(MockDirectGpuBackend.Create(new MockBackendState())) { }

        public override IGpuBuffer AllocateBuffer(float[] values)
        {
            if (FailAllocation) throw new OutOfMemoryException("Injected device allocation failure.");
            var buffer = new MockGpuBuffer((float[])values.Clone());
            Allocations.Add(buffer);
            return FailBufferDisposal ? new ThrowingDisposalBuffer(buffer) : buffer;
        }

        public override void Synchronize()
        {
            if (FailSynchronization) throw new InvalidOperationException("Injected device synchronization failure.");
        }
    }
}
