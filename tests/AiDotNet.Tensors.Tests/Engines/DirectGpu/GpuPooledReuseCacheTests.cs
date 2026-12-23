#nullable enable
#if NETCOREAPP
using System;
using System.IO;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Device copies keyed by a host array, vector or tensor must not outlive the values they were made from: a pooled
/// array that comes back holding another weight, or a weight written in place, is the same key.
/// </summary>
/// <remarks>The slice-cache and external-array cases run on the mock device, so they need no GPU.</remarks>
[Collection("DirectGpuSerial")]
public sealed class GpuPooledReuseCacheTests
{
    private static float[] Values(int length, int seed)
    {
        var random = new Random(seed);
        var values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return values;
    }

    private static void AssertClose(float[] expected, float[] actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    public static TheoryData<string> Changes => new() { "pooled reuse", "vector write", "span write" };

    // Writes `next` into the array the way `change` names; a reuse also gives it a new owner (storage and vector).
    private static Tensor<float> Change(string change, Tensor<float> owner, float[] array, float[] next, int[] shape)
    {
        switch (change)
        {
            case "pooled reuse":
                PooledArrayRecycling.Notify(array);
                next.CopyTo(array, 0);
                return Tensor<float>.FromVector(Vector<float>.WrapMemory(array), shape);
            case "vector write":
                for (int i = 0; i < next.Length; i++) owner.DataVector[i] = next[i];
                return owner;
            default:
                next.AsSpan().CopyTo(owner.AsWritableSpan());
                owner.IncrementVersion();
                return owner;
        }
    }

    private static float[] Backing(Tensor<float> tensor)
        => tensor.GetBackingArrayForCacheLookupUnsafe() ?? throw new InvalidOperationException("No backing array.");

    [Theory]
    [MemberData(nameof(Changes))]
    public void SliceCache_IsNotServedStale(string change)
    {
        var (engine, _, _) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: false);
        using (engine)
        {
            var cpu = new CpuEngine();
            var x = new Tensor<float>(new[] { 2, 4 }, new Vector<float>(Values(8, 1)));
            var flat = Tensor<float>.FromVector(new Vector<float>(Values(256, 2)), new[] { 256 });
            var array = Backing(flat);
            var view = flat.Slice(0, 64, 96).Reshape(4, 8);
            engine.RegisterPersistentTensor(view, PersistentTensorRole.Weights);
            AssertClose(cpu.TensorMatMul(x, view).ToArray(), engine.TensorMatMul(x, view).ToArray(), 1e-5f);
            engine.DropActivationCache();

            flat = Change(change, flat, array, Values(256, 3), new[] { 256 });
            Assert.Same(array, Backing(flat));
            view = flat.Slice(0, 64, 96).Reshape(4, 8);
            engine.RegisterPersistentTensor(view, PersistentTensorRole.Weights);
            var fresh = new Tensor<float>(new[] { 4, 8 }, new Vector<float>(view.ToArray()));
            AssertClose(cpu.TensorMatMul(x, fresh).ToArray(), engine.TensorMatMul(x, view).ToArray(), 1e-5f);
        }
    }

    [Theory]
    [MemberData(nameof(Changes))]
    public void ExternalArrayEpoch_IsNotServedStale(string change)
    {
        var (engine, _, _) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: true);
        using (engine)
        {
            var cpu = new CpuEngine();
            var x = new Tensor<float>(new[] { 2, 4 }, new Vector<float>(Values(8, 1)));
            var array = Values(32, 2);
            var weight = Tensor<float>.FromVector(Vector<float>.WrapMemory(array), new[] { 4, 8 });
            Assert.Same(array, Backing(weight));
            AssertClose(cpu.TensorMatMul(x, weight).ToArray(), engine.TensorMatMul(x, weight).ToArray(), 1e-5f);

            weight = Change(change, weight, array, Values(32, 3), new[] { 4, 8 });
            var fresh = new Tensor<float>(new[] { 4, 8 }, new Vector<float>(weight.ToArray()));
            AssertClose(cpu.TensorMatMul(x, fresh).ToArray(), engine.TensorMatMul(x, weight).ToArray(), 1e-5f);
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Changes))]
    public void OpenCl_WinogradFilterTransform_IsNotServedStale(string change)
    {
        const int b = 2, c = 8, h = 6, w = 6, k = 5;
        using var backend = new OpenClBackend();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        var shape = new[] { k, c, 3, 3 };
        var kernel = new Tensor<float>(shape, new Vector<float>(Values(k * c * 9, 2)));
        var array = Backing(kernel);
        using var xb = backend.AllocateBuffer(Values(b * c * h * w, 1));

        float[] Run(Tensor<float> weights, bool cached)
        {
            using var wb = backend.AllocateBuffer(weights.ToArray());
            using var yb = backend.AllocateBuffer(b * k * h * w);
            var args = new TunedConv2DArgs(xb, wb, yb, b, c, h, w, k, h, w, 3, 3, 1, 1, 1, 1, 1, 1);
            using (ConvWeightIdentity.Enter(cached ? Backing(weights) : null, weights.GpuCacheVersion))
                Assert.True(backend.TryConv2DForwardWinograd(args));
            backend.Synchronize();
            return backend.DownloadBuffer(yb);
        }

        AssertClose(Run(kernel, cached: false), Run(kernel, cached: true), 1e-5f);
        kernel = Change(change, kernel, array, Values(k * c * 9, 3), shape);
        Assert.Same(array, Backing(kernel));
        AssertClose(Run(kernel, cached: false), Run(kernel, cached: true), 1e-5f);
    }

    [SkippableFact]
    public void Float64Residency_APooledTensorHandedOutAgain_IsNotServedStale()
    {
        using var emulationAllowed = new GpuExecutionPolicyScope(GpuExecutionPolicy.PreserveOnDevice);
        Skip.IfNot(AiDotNetEngine.Current is DirectGpuTensorEngine engine && engine.QueryBackend is IGpuFloat64Elementwise
            { SupportsFloat64Elementwise: true }, "No device with double-precision kernels on this host.");
        var gpu = (DirectGpuTensorEngine)AiDotNetEngine.Current;
        int length = DirectGpuTensorEngine.Float64ElementwiseMinLength + 4097;
        var random = new Random(1);
        var next = new double[length];
        for (int i = 0; i < length; i++) next[i] = random.NextDouble() - 0.5;

        AutoTensorCache.Clear();
        try
        {
            var x = AutoTensorCache.RentOrAllocate<double>(new[] { length });
            using (var lease = x.LeaseWritable()) lease.Span.Fill(2.0);
            var y = new Tensor<double>(new[] { length });
            gpu.RegisterPersistentTensor(x, PersistentTensorRole.Weights);
            gpu.RegisterPersistentTensor(y, PersistentTensorRole.Weights);
            _ = ((IEngine)gpu).TensorAdd(x, y).ToArray();
            Assert.True(gpu.IsTypedResident(x), "The operand is not resident, so the test would not reach the cache.");

            var vector = x.DataVector;
            AutoTensorCache.Return(x);
            var again = AutoTensorCache.RentOrAllocate<double>(new[] { length });
            Assert.Same(vector, again.DataVector);
            using (var lease = again.LeaseWritable()) next.AsSpan().CopyTo(lease.Span); // as an engine op fills its result
            Assert.Equal(((IEngine)new CpuEngine()).TensorAdd(again, y).ToArray(), ((IEngine)gpu).TensorAdd(again, y).ToArray());
        }
        finally { AutoTensorCache.Clear(); }
    }

    private static void ConfigureBf16Store(string dir) => WeightRegistry.Configure(new GpuOffloadOptions
    {
        StreamingBackingStorePath = dir,
        StreamingPoolMaxResidentBytes = 1024L * 1024,
        StreamingStoreDtype = StreamingStoreDtype.Bf16,
    });

    private static Tensor<float> RegisteredBf16Weight()
    {
        var weight = new Tensor<float>(new[] { 8, 5 });
        for (int i = 0; i < weight.Length; i++) weight.SetFlat(i, (i % 9 - 4) / 16f);
        weight.Lifetime = WeightLifetime.Streaming;
        WeightRegistry.RegisterWeight(weight);
        return weight;
    }

    private static float[] ReRegisterWithNewValuesAfterAReset(Tensor<float> weight, string dir)
    {
        _ = weight.ToArray(); // registering dropped the host array: read it back while the store still exists
        WeightRegistry.UnregisterWeight(weight);
        WeightRegistry.Reset();
        ConfigureBf16Store(dir);
        var next = new float[weight.Length];
        for (int i = 0; i < next.Length; i++) next[i] = (i % 7 - 3) / 8f; // exact in bf16
        weight.CopyFromArray(next);
        WeightRegistry.RegisterWeight(weight);
        return next;
    }

    [Fact]
    public void Bf16Weight_RegisteredAgainAfterAReset_HasANewHandleAndTheNewValues()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-bf16-reuse-{Guid.NewGuid():N}");
        try
        {
            WeightRegistry.SetStreamingExecutionTraining(false);
            ConfigureBf16Store(dir);
            var weight = RegisteredBf16Weight();
            long handle = weight.StreamingPoolHandle;
            Assert.True(handle >= 0);

            var next = ReRegisterWithNewValuesAfterAReset(weight, dir);

            Assert.True(WeightRegistry.HasBf16Store(weight), "The weight has no bf16 store, so the GPU test would not reach the copy.");
            Assert.NotEqual(handle, weight.StreamingPoolHandle);
            Assert.Equal(next, weight.ToArray());
        }
        finally
        {
            WeightRegistry.SetStreamingExecutionTraining(null);
            WeightRegistry.Reset();
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [SkippableFact]
    public void Bf16Weight_RegisteredAgainAfterAReset_IsNotServedStale()
    {
        Skip.IfNot(AiDotNetEngine.Current is DirectGpuTensorEngine, "No GPU engine on this host.");
        var gpu = (DirectGpuTensorEngine)AiDotNetEngine.Current;
        Skip.IfNot(gpu.QueryBackend is IBf16WidenBackend { CanWidenBf16: true }, "The device has no bf16 widening.");
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-bf16-reuse-{Guid.NewGuid():N}");
        try
        {
            WeightRegistry.SetStreamingExecutionTraining(false);
            ConfigureBf16Store(dir);
            var x = new Tensor<float>(new[] { 3, 8 }, new Vector<float>(Values(24, 1)));
            var weight = RegisteredBf16Weight();
            _ = gpu.FusedLinear(x, weight, null, FusedActivationType.None).ToArray();
            Assert.NotNull(gpu.Bf16DeviceCopyOf(weight));

            var next = ReRegisterWithNewValuesAfterAReset(weight, dir);
            Assert.NotNull(gpu.Bf16DeviceCopyOf(weight)); // the old copy is still there to be matched by mistake

            var fresh = new Tensor<float>(new[] { 8, 5 }, new Vector<float>(next));
            var expected = new CpuEngine().FusedLinear(x, fresh, null, FusedActivationType.None).ToArray();
            AssertClose(expected, gpu.FusedLinear(x, weight, null, FusedActivationType.None).ToArray(), 1e-5f);
        }
        finally
        {
            WeightRegistry.SetStreamingExecutionTraining(null);
            WeightRegistry.Reset();
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }
}
#endif
