using System;
using System.Reflection;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Every way of writing a tensor's backing memory must invalidate the forms cached from it (transposed convolution
/// kernels, packed GEMM panels), which are keyed by the array's identity: raw arrays, spans and memories, writes through
/// the shared vector, device downloads, compiled plans that refill captured arrays, and an exported address.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class RawWriteDerivedCacheTests
{
    private static readonly int[] KernelShape = { 256, 64, 3, 3 };
    private const int KernelLength = 256 * 64 * 9;

    private static float[] Pattern(int length, int seed)
    {
        var random = new Random(seed);
        var values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return values;
    }

    private static float[] Backing(Tensor<float> tensor)
        => tensor.GetBackingArrayForCacheLookupUnsafe() ?? throw new InvalidOperationException("The tensor has no backing array.");

    // The route that owns the transposed-kernel cache; Windows dispatches this shape elsewhere, Linux and macOS take it.
    private static float[] Im2ColGemm(float[] input, float[] kernel)
    {
        var route = typeof(CpuEngine).GetMethod("Conv2DIm2colGemm", BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new MissingMethodException(nameof(CpuEngine), "Conv2DIm2colGemm");
        var output = new float[256 * 16];
        route.Invoke(null, new object[] { input, kernel, output, 1, 64, 8, 8, 256, 3, 3, 4, 4, 2, 2, 1, 1, 1, 1 });
        return output;
    }

    private static void Write(string path, Tensor<float> kernel, float[] values)
    {
        switch (path)
        {
            case "Data": values.AsSpan().CopyTo(kernel.Data.Span); break;
            case "DataUnmarked": values.AsSpan().CopyTo(kernel.DataUnmarked.Span); break;
            case "RawWritableStorageSpan": values.AsSpan().CopyTo(kernel.RawWritableStorageSpan); break;
            case "GetDataArrayForWrite": values.CopyTo(kernel.GetDataArrayForWrite(), 0); break;
            case "LeaseArray": { using var lease = kernel.LeaseArray(); values.CopyTo(lease.Array, 0); break; }
            case "LeaseWritable": { using var lease = kernel.LeaseWritable(); values.AsSpan().CopyTo(lease.Span); break; }
            case "LiveArrayAllowingPadding":
                values.CopyTo(kernel.GetLiveBackingArrayAllowingPaddingOrNull() ?? throw new InvalidOperationException("No live array."), 0);
                break;
            case "ContiguousWrite":
                values.CopyTo(kernel.GetCpuBackingForContiguousWrite(out int offset) ?? throw new InvalidOperationException("No array."), offset);
                break;
            case "VectorIndexer": { var v = kernel.DataVector; for (int i = 0; i < values.Length; i++) v[i] = values[i]; break; }
            case "VectorSpan": values.AsSpan().CopyTo(kernel.DataVector.AsWritableSpan()); break;
            case "VectorMemory": values.AsSpan().CopyTo(kernel.DataVector.AsWritableMemory().Span); break;
            case "VectorArray": values.CopyTo(kernel.DataVector.GetDataArray(), 0); break;
            case "VectorAddInPlace":
                {
                    var delta = new float[values.Length];
                    var now = kernel.ToArray();
                    for (int i = 0; i < delta.Length; i++) delta[i] = values[i] - now[i];
                    kernel.DataVector.AddInPlace(new Vector<float>(delta));
                    break;
                }
            case "SetFlat": for (int i = 0; i < values.Length; i++) kernel.SetFlat(i, values[i]); break;
            case "CopyFromArray": kernel.CopyFromArray(values); break;
            case "DeviceDownload":
                {
                    // A deferred device result lands in the array on the next host read.
                    var array = Backing(kernel);
                    HostSync.Register(array, key => values.CopyTo((float[])key, 0));
                    HostSync.TryMaterialize(array);
                    break;
                }
            case "RandomUniformInto": new CpuEngine().TensorRandomUniformRangeInto(kernel, -1f, 1f, 5); break;
            case "RandomUniformIntoUnseeded": new CpuEngine().TensorRandomUniformRangeInto(kernel, -1f, 1f); break;
            case "RandomNormalInto": new CpuEngine().TensorRandomNormalInto(kernel, 0f, 1f); break;
            case "DLPack":
                {
                    // Import aliases the exported memory, as a consumer in another library would.
                    var alias = Tensor<float>.FromDLPack(kernel.ToDLPack());
                    Im2ColGemm(Pattern(64 * 8 * 8, 1), Backing(kernel)); // derived again after the export
                    alias.CopyFromArray(values);
                    alias.Dispose();
                    break;
                }
            default: throw new ArgumentOutOfRangeException(nameof(path), path, null);
        }
    }

    [Theory]
    [InlineData("Data")]
    [InlineData("DataUnmarked")]
    [InlineData("RawWritableStorageSpan")]
    [InlineData("GetDataArrayForWrite")]
    [InlineData("LeaseArray")]
    [InlineData("LeaseWritable")]
    [InlineData("LiveArrayAllowingPadding")]
    [InlineData("ContiguousWrite")]
    [InlineData("VectorIndexer")]
    [InlineData("VectorSpan")]
    [InlineData("VectorMemory")]
    [InlineData("VectorArray")]
    [InlineData("VectorAddInPlace")]
    [InlineData("SetFlat")]
    [InlineData("CopyFromArray")]
    [InlineData("DeviceDownload")]
    [InlineData("RandomUniformInto")]
    [InlineData("RandomUniformIntoUnseeded")]
    [InlineData("RandomNormalInto")]
    [InlineData("DLPack")]
    public void AWriteThroughAnyPath_IsNotServedStale(string path)
    {
        var input = Pattern(64 * 8 * 8, 1);
        var kernel = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 2)));
        var array = Backing(kernel);
        var before = Im2ColGemm(input, array);

        Write(path, kernel, Pattern(KernelLength, 3));
        Assert.Same(array, Backing(kernel)); // written in place: the cache key did not change

        var after = Im2ColGemm(input, array);
        Assert.Equal(Im2ColGemm(input, (float[])array.Clone()), after);
        Assert.NotEqual(before, after); // the write really changed the result
    }

    [Fact]
    public void ReadingAFixedWeight_DoesNotRebuildItsDerivedForms()
    {
        var input = Pattern(64 * 8 * 8, 1);
        var kernel = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 2)));
        var array = Backing(kernel);
        Im2ColGemm(input, array);

        long builds = SimdGemm.DerivedWeightBuildsOnThisThread;
        for (int i = 0; i < 3; i++)
        {
            // What inference does with a layer's weights between two calls.
            _ = kernel.GetDataArray();
            _ = kernel.GetLiveBackingArrayOrNull();
            _ = kernel.AsSpan().Length;
            _ = kernel.ReadRealized().Length;
            using (var lease = kernel.LeaseReadMemory()) _ = lease.Memory.Length;
            Im2ColGemm(input, array);
        }
        Assert.Equal(builds, SimdGemm.DerivedWeightBuildsOnThisThread);
    }

    [Fact]
    public void AnArrayRewrittenByAPlan_IsCachedAgainOnceItHasANewOwner()
    {
        var input = Pattern(64 * 8 * 8, 1);
        var array = Pattern(KernelLength, 2);
        SimdGemm.MarkRewrittenInPlace(array);
        Im2ColGemm(input, array);
        long builds = SimdGemm.DerivedWeightBuildsOnThisThread;
        Im2ColGemm(input, array);
        Assert.Equal(builds + 1, SimdGemm.DerivedWeightBuildsOnThisThread);

        PooledArrayRecycling.Notify(array);
        Im2ColGemm(input, array);
        builds = SimdGemm.DerivedWeightBuildsOnThisThread;
        Im2ColGemm(input, array);
        Assert.Equal(builds, SimdGemm.DerivedWeightBuildsOnThisThread);
    }

    [Fact]
    public void CompiledInferencePlan_WithSharedWeights_PreservesTheSnapshot()
    {
        var engine = new CpuEngine();
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            var input = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 2, 3 });
            var weight = new Tensor<float>(new float[] { 1, 0, 0, 1, 1, 1 }, new[] { 3, 2 });
            var snapshot = (Tensor<float>)weight.CloneShared();
            var before = snapshot.ToArray();
            Assert.True(weight.IsCowShared);
            using var cache = new CompiledModelCache<float>();
            var plan = cache.GetOrCompileInference(input, () => engine.TensorMatMul(input, weight));
            Assert.Equal(engine.TensorMatMul(input, snapshot).ToArray(), plan.Execute().ToArray());
            weight.CopyFromArray(new float[] { 2, 1, 2, 1, 2, 1 });
            Assert.Equal(engine.TensorMatMul(input, weight).ToArray(), plan.Execute().ToArray());
            Assert.Equal(before, snapshot.ToArray());
        }
        finally { AiDotNetEngine.Current = prior; }
    }

    [Fact]
    public void CompiledInferencePlan_WithAComputedKernel_FollowsTheWeight()
    {
        var engine = new CpuEngine();
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            var input = new Tensor<float>(new[] { 1, 64, 8, 8 }, new Vector<float>(Pattern(64 * 8 * 8, 1)));
            var weight = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 2)));
            using var cache = new CompiledModelCache<float>();
            var plan = cache.GetOrCompileInference(input, () =>
                engine.Conv2D(input, engine.TensorTanh(engine.TensorMultiplyScalar(weight, 0.5f)), 2, 1, 1));
            for (int seed = 2; seed < 6; seed++)
            {
                weight.CopyFromArray(Pattern(KernelLength, seed));
                var kernel = engine.TensorTanh(engine.TensorMultiplyScalar(weight, 0.5f)).ToArray();
                var expected = engine.Conv2D(input, new Tensor<float>(KernelShape, new Vector<float>(kernel)), 2, 1, 1).ToArray();
                Assert.Equal(expected, plan.Execute().ToArray());
            }
        }
        finally { AiDotNetEngine.Current = prior; }
    }

    [Fact]
    public void CompiledTrainingPlan_WithAComputedKernel_FollowsTheWeight()
    {
        var engine = new CpuEngine();
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            var input = new Tensor<float>(new[] { 1, 64, 8, 8 }, new Vector<float>(Pattern(64 * 8 * 8, 1)));
            var weight = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 2)));
            float Loss(Tensor<float> w)
            {
                var y = engine.Conv2D(input, engine.TensorTanh(engine.TensorMultiplyScalar(w, 0.5f)), 2, 1, 1);
                return engine.ReduceSum(engine.TensorMultiply(y, y), null)[0];
            }

            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.Enable())
            {
                var y = engine.Conv2D(input, engine.TensorTanh(engine.TensorMultiplyScalar(weight, 0.5f)), 2, 1, 1);
                engine.ReduceSum(engine.TensorMultiply(y, y), null);
                plan = scope.CompileTraining(new[] { weight });
            }
            using (plan)
            {
                for (int seed = 2; seed < 6; seed++)
                {
                    weight.CopyFromArray(Pattern(KernelLength, seed));
                    float expected = Loss(new Tensor<float>(KernelShape, new Vector<float>(weight.ToArray())));
                    Assert.Equal(expected, plan.Step()[0], Math.Abs(expected) * 1e-5f);
                }
            }
        }
        finally { AiDotNetEngine.Current = prior; }
    }

    [Fact]
    public void ConvWeightIdentity_ChangesWhenThePooledArrayIsReusedOrWritten()
    {
        // The identity a backend caches a Winograd filter transform under. The new owner's storage starts at the same
        // version the previous owner's transform was recorded at, so the array's own version must tell them apart.
        static long Version(object key)
        {
            using var scope = ConvWeightIdentity.Enter(key, 0);
            Assert.True(ConvWeightIdentity.TryGet(out var seen, out long version));
            Assert.Same(key, seen);
            return version;
        }

        var array = Pattern(KernelLength, 2);
        long first = Version(array);
        Assert.Equal(first, Version(array)); // an unchanged weight keeps its transform
        PooledArrayRecycling.Notify(array);
        long reused = Version(array);
        Assert.NotEqual(first, reused);
        Vector<float>.WrapMemory(array)[0] = 7f;
        Assert.NotEqual(reused, Version(array));
    }

    // A vector remembers that its array had no cached form; each of these changes that after it was remembered.
    [Fact]
    public void AWriteAfterCaching_IsSeen_WhenTheVectorWasWrittenBefore()
    {
        var array = Pattern(64, 1);
        var vector = Vector<float>.WrapMemory(array);
        SimdGemm.MarkWeightDirty(new float[1]);   // some entry exists, so the write below looks the array up
        vector[0] = 1;
        long cached = SimdGemm.WeightArrayVersionForCaching(array);
        vector[0] = 2;
        long afterFirst = SimdGemm.WeightArrayVersionOf(array);
        vector[0] = 3;
        Assert.NotEqual(cached, afterFirst);
        Assert.NotEqual(afterFirst, SimdGemm.WeightArrayVersionOf(array));
    }

    [Fact]
    public void AWriteThroughAnotherVectorOverTheSameArray_IsSeen()
    {
        var array = Pattern(64, 2);
        var one = Vector<float>.WrapMemory(array);
        var other = new Tensor<float>(new[] { 8, 8 }, Vector<float>.WrapMemory(array));
        SimdGemm.MarkWeightDirty(new float[1]);
        one[0] = 1;
        other[0] = 1;
        other[1, 1] = 1;
        long cached = SimdGemm.WeightArrayVersionForCaching(array);
        other[0] = 2;
        long afterFlat = SimdGemm.WeightArrayVersionOf(array);
        Assert.NotEqual(cached, afterFlat);
        other[1, 1] = 2;
        long afterTwoIndices = SimdGemm.WeightArrayVersionOf(array);
        Assert.NotEqual(afterFlat, afterTwoIndices);
        one[0] = 2;
        Assert.NotEqual(afterTwoIndices, SimdGemm.WeightArrayVersionOf(array));
        Assert.Equal(2f, array[0]);
        Assert.Equal(2f, array[9]);
    }

    [Fact]
    public void AWriteAfterTheArrayWasSwappedForACachedOne_IsSeen()
    {
        var vector = new Vector<float>(64);
        var next = Pattern(64, 3);
        long cached = SimdGemm.WeightArrayVersionForCaching(next);
        vector[0] = 1;   // remembers that the first array has no entry
        vector.MaterializeBacking(next);
        vector[0] = 2;
        Assert.Equal(2f, next[0]);
        Assert.NotEqual(cached, SimdGemm.WeightArrayVersionOf(next));
    }

    [Fact]
    public void AWriteBetweenInsertingAndCountingAnEntry_DoesNotHideLaterWrites()
    {
        var array = Pattern(64, 4);
        var vector = Vector<float>.WrapMemory(array);
        SimdGemm.MarkWeightDirty(new float[1]);
        long cached;
        SimdGemm.BeforePublishForTests = () => vector[0] = 1;
        try { cached = SimdGemm.WeightArrayVersionForCaching(array); }
        finally { SimdGemm.BeforePublishForTests = null; }
        vector[0] = 2;
        Assert.NotEqual(cached, SimdGemm.WeightArrayVersionOf(array));
    }

    // A write racing with the caching of its array must be in the contents the cache reads, or move the version. The
    // writer has no fence between its store and its check; without the process-wide barrier on the caching side both
    // can miss each other. Two cores are needed for that, so this can only catch it, never prove its absence.
    [Fact]
    public void AWriteRacingWithTheFirstCaching_IsReadOrInvalidates()
    {
        const int rounds = 20000;
        var arrays = new float[rounds][];
        var vectors = new Vector<float>[rounds];
        for (int i = 0; i < rounds; i++) vectors[i] = Vector<float>.WrapMemory(arrays[i] = new float[4]);
        SimdGemm.MarkWeightDirty(new float[1]);
        int writerAt = -1, cacherAt = -1, lost = 0;
        var writer = new System.Threading.Thread(() =>
        {
            for (int i = 0; i < rounds; i++)
            {
                vectors[i][1] = 1;   // remembers that the array has no entry
                System.Threading.Volatile.Write(ref writerAt, i);
                while (System.Threading.Volatile.Read(ref cacherAt) < i) { }
                vectors[i][0] = 1;
            }
            System.Threading.Volatile.Write(ref writerAt, rounds);
        }) { IsBackground = true };
        writer.Start();
        var seen = new float[rounds];
        var versions = new long[rounds];
        for (int i = 0; i < rounds; i++)
        {
            while (System.Threading.Volatile.Read(ref writerAt) < i) { }
            System.Threading.Volatile.Write(ref cacherAt, i);
            versions[i] = SimdGemm.WeightArrayVersionForCaching(arrays[i]);
            seen[i] = System.Threading.Volatile.Read(ref arrays[i][0]);
        }
        Assert.True(writer.Join(60000), "the writer did not finish");
        for (int i = 0; i < rounds; i++)
            if (seen[i] == 0f && SimdGemm.WeightArrayVersionOf(arrays[i]) == versions[i]) lost++;
        Assert.True(lost == 0, $"{lost} of {rounds} writes were neither read nor invalidated the cached form");
    }

    [Fact]
    public void AutoTensorCache_ReuseMovesTheVersionDeviceCopiesAreStampedWith()
    {
        // The double-precision residency table is keyed by the data vector, and the pool hands the same tensor, vector
        // and storage back: only the version can tell the new owner's values from the previous owner's.
        AutoTensorCache.Clear();
        try
        {
            var first = AutoTensorCache.RentOrAllocate<double>(new[] { 64, 64 });
            var vector = first.DataVector;
            int version = first.GpuCacheVersion;
            AutoTensorCache.Return(first);
            var second = AutoTensorCache.RentOrAllocate<double>(new[] { 64, 64 });
            Assert.Same(vector, second.DataVector);
            Assert.NotEqual(version, second.GpuCacheVersion);
        }
        finally { AutoTensorCache.Clear(); }
    }

    [Fact]
    public void StreamingPoolHandles_AreNotReusedByALaterPool()
    {
        // A bf16 device copy is validated by its weight's handle. A pool made after a reset that counted from 1 again
        // would give a re-registered weight the handle its old copy was made under.
        long first, second;
        using (var pool = new StreamingTensorPool(new GpuOffloadOptions())) first = pool.Register(new byte[64]);
        using (var pool = new StreamingTensorPool(new GpuOffloadOptions())) second = pool.Register(new byte[64]);
        Assert.NotEqual(first, second);
    }
}

/// <summary>
/// Caches of derived weights (transposed convolution kernels, packed GEMM panels) are keyed by the identity of the
/// weight array. An array that goes back to a pool and is rented again with new contents is the same key: the cache
/// must not hand the new owner the derived form of the previous owner's values.
/// </summary>
/// <remarks>
/// The kernel here is a computed tensor, as a weight-standardised convolution computes its kernel every forward: an
/// engine op's output, rented from <see cref="AutoTensorCache"/>, returned, and rented by the next op. Engine ops write
/// their outputs without calling <see cref="SimdGemm.MarkWeightDirty"/>, so nothing but the pool sees the reuse.
/// </remarks>
[Collection("EngineCurrentGlobalState")]
public class PooledArrayDerivedWeightCacheTests
{
    private static readonly int[] KernelShape = { 256, 64, 3, 3 };
    private const int KernelLength = 256 * 64 * 9;

    private static float[] Pattern(int length, int seed)
    {
        var random = new Random(seed);
        var values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return values;
    }

    private static float[] Backing(Tensor<float> tensor)
        => tensor.GetBackingArrayForCacheLookupUnsafe() ?? throw new InvalidOperationException("The tensor has no backing array.");

    /// <summary>Rents a pooled tensor holding <paramref name="values"/> the way an engine op produces one.</summary>
    private static Tensor<float> PooledCopy(CpuEngine engine, int[] shape, float[] values)
        => engine.TensorMultiplyScalar(new Tensor<float>(shape, new Vector<float>(values)), 1f);

    // Windows sends this shape to the adaptive route, so the im2col+GEMM route that owns the transposed-kernel cache
    // is called directly; it is the route Linux and macOS take.
    private static void Im2ColGemm(float[] input, float[] kernel, float[] output)
    {
        var route = typeof(CpuEngine).GetMethod("Conv2DIm2colGemm", BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new MissingMethodException(nameof(CpuEngine), "Conv2DIm2colGemm");
        route.Invoke(null, new object[] { input, kernel, output, 1, 64, 8, 8, 256, 3, 3, 4, 4, 2, 2, 1, 1, 1, 1 });
    }

    [Fact]
    public void TransposedKernelCache_DoesNotServeAPooledArraysPreviousContents()
    {
        var engine = new CpuEngine();
        AutoTensorCache.Clear();
        try
        {
            var input = Pattern(64 * 8 * 8, 1);
            var first = Pattern(KernelLength, 2);
            var second = Pattern(KernelLength, 3);

            var kernel1 = PooledCopy(engine, KernelShape, first);
            var firstArray = Backing(kernel1);
            Im2ColGemm(input, firstArray, new float[256 * 16]);
            AutoTensorCache.Return(kernel1);

            var kernel2 = PooledCopy(engine, KernelShape, second);
            Assert.Same(firstArray, Backing(kernel2)); // the pool handed the same array back
            var pooled = new float[256 * 16];
            Im2ColGemm(input, Backing(kernel2), pooled);

            var fresh = new float[256 * 16];
            Im2ColGemm(input, (float[])second.Clone(), fresh);
            Assert.Equal(fresh, pooled);
        }
        finally
        {
            AutoTensorCache.Clear();
        }
    }

    [Fact]
    public void Conv2D_PublicRoute_DoesNotServeAPooledKernelsPreviousContents()
    {
        var engine = new CpuEngine();
        AutoTensorCache.Clear();
        try
        {
            var input = new Tensor<float>(new[] { 1, 64, 8, 8 }, new Vector<float>(Pattern(64 * 8 * 8, 1)));
            var second = Pattern(KernelLength, 3);

            var kernel1 = PooledCopy(engine, KernelShape, Pattern(KernelLength, 2));
            var firstArray = Backing(kernel1);
            _ = engine.Conv2D(input, kernel1, 2, 1, 1);
            AutoTensorCache.Return(kernel1);

            var kernel2 = PooledCopy(engine, KernelShape, second);
            Assert.Same(firstArray, Backing(kernel2));
            var pooled = engine.Conv2D(input, kernel2, 2, 1, 1).ToArray();
            var fresh = engine.Conv2D(input, new Tensor<float>(KernelShape, new Vector<float>(second)), 2, 1, 1).ToArray();
            Assert.Equal(fresh, pooled);
        }
        finally
        {
            AutoTensorCache.Clear();
        }
    }

    // The int8 packed route is compiled for .NET 5 and later only.
    public static TheoryData<string> PackedGemmRoutes => new()
    {
        "float",
#if NET5_0_OR_GREATER
        "int8",
#endif
    };

    [Theory]
    [MemberData(nameof(PackedGemmRoutes))]
    public void PackedGemmCache_DoesNotServeAPooledArraysPreviousContents(string route)
    {
        const int m = 256, k = 512, n = 512;
        var engine = new CpuEngine();
        AutoTensorCache.Clear();
        try
        {
            void Gemm(float[] a, float[] b, float[] c)
            {
#if NET5_0_OR_GREATER
                if (route == "int8")
                {
                    SimdGemm.SgemmWithInt8CachedB(a, b, c, m, k, n);
                    return;
                }
#endif
                Assert.Equal("float", route);
                SimdGemm.SgemmWithCachedB(a, b, c, m, k, n);
            }

            var a = Pattern(m * k, 4);
            var second = Pattern(k * n, 6);
            var b1 = PooledCopy(engine, new[] { k, n }, Pattern(k * n, 5));
            var firstArray = Backing(b1);
            Gemm(a, firstArray, new float[m * n]);
            AutoTensorCache.Return(b1);

            var b2 = PooledCopy(engine, new[] { k, n }, second);
            Assert.Same(firstArray, Backing(b2));
            var pooled = new float[m * n];
            Gemm(a, Backing(b2), pooled);
            var fresh = new float[m * n];
            Gemm(a, (float[])second.Clone(), fresh);
            Assert.Equal(fresh, pooled);
        }
        finally
        {
            AutoTensorCache.Clear();
        }
    }

    [Fact]
    public void TensorMatMul_PooledOneHotB_ChangedOffTheFingerprintSamples_IsNotServedStale()
    {
        // A selection or routing matrix computed per batch: one 1 per row, at columns that avoid the sampled
        // fingerprint positions (every 256th element and the last), so only the array version can tell them apart.
        const int k = 512, n = 512;
        float[] OneHot(int shift)
        {
            var values = new float[k * n];
            for (int i = 0; i < k; i++)
            {
                int col = (i * 7 + shift) % n;
                while ((i * n + col) % 256 == 0 || i * n + col == k * n - 1) col = (col + 1) % n;
                values[i * n + col] = 1f;
            }
            return values;
        }

        var engine = new CpuEngine();
        AutoTensorCache.Clear();
        try
        {
            var a = new Tensor<float>(new[] { 64, k }, new Vector<float>(Pattern(64 * k, 7)));
            var b1 = PooledCopy(engine, new[] { k, n }, OneHot(0));
            var firstArray = Backing(b1);
            _ = engine.TensorMatMul(a, b1);
            AutoTensorCache.Return(b1);

            var second = OneHot(3);
            var b2 = PooledCopy(engine, new[] { k, n }, second);
            Assert.Same(firstArray, Backing(b2));
            var pooled = engine.TensorMatMul(a, b2).ToArray();
            var fresh = engine.TensorMatMul(a, new Tensor<float>(new[] { k, n }, new Vector<float>(second))).ToArray();
            Assert.Equal(fresh, pooled);
        }
        finally
        {
            AutoTensorCache.Clear();
        }
    }

    [Fact]
    public void DoublePackedBCache_PooledB_ChangedOffTheFingerprintSamples_IsNotServedStale()
    {
        // B [256, 256] = 65,536 elements is above the fingerprint's full-scan size, so it samples every 64th element.
        const int m = 64, k = 256, n = 256;
        var random = new Random(8);
        var first = new double[k * n];
        for (int i = 0; i < first.Length; i++) first[i] = random.NextDouble() - 0.5;
        var second = (double[])first.Clone();
        second[1] += 1.0; // not a sampled position
        var a = new double[m * k];
        for (int i = 0; i < a.Length; i++) a[i] = random.NextDouble() - 0.5;

        var engine = new CpuEngine();
        AutoTensorCache.Clear();
        try
        {
            var b1 = engine.TensorMultiplyScalar(new Tensor<double>(new[] { k, n }, new Vector<double>(first)), 1.0);
            var firstArray = b1.GetBackingArrayForCacheLookupUnsafe() ?? throw new InvalidOperationException("No backing array.");
            SimdGemm.DgemmWithCachedB(a, firstArray, new double[m * n], m, k, n);
            AutoTensorCache.Return(b1);

            var b2 = engine.TensorMultiplyScalar(new Tensor<double>(new[] { k, n }, new Vector<double>(second)), 1.0);
            var secondArray = b2.GetBackingArrayForCacheLookupUnsafe() ?? throw new InvalidOperationException("No backing array.");
            Assert.Same(firstArray, secondArray);
            var pooled = new double[m * n];
            SimdGemm.DgemmWithCachedB(a, secondArray, pooled, m, k, n);
            var fresh = new double[m * n];
            SimdGemm.DgemmWithCachedB(a, (double[])second.Clone(), fresh, m, k, n);
            Assert.Equal(fresh, pooled);
        }
        finally
        {
            AutoTensorCache.Clear();
        }
    }

    [Fact]
    public void TransposedKernelCache_AWriteThroughAsWritableSpan_IsNotServedStale()
    {
        var input = Pattern(64 * 8 * 8, 1);
        var second = Pattern(KernelLength, 3);
        var kernel = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 2)));
        var array = Backing(kernel);
        Im2ColGemm(input, array, new float[256 * 16]);

        second.AsSpan().CopyTo(kernel.AsWritableSpan());
        var after = new float[256 * 16];
        Im2ColGemm(input, array, after);
        var fresh = new float[256 * 16];
        Im2ColGemm(input, (float[])second.Clone(), fresh);
        Assert.Equal(fresh, after);
    }

    [Fact]
    public void Conv2D_InPlaceUpdateOfACachedKernel_IsNotServedStale()
    {
        var engine = new CpuEngine();
        var input = new Tensor<float>(new[] { 1, 64, 8, 8 }, new Vector<float>(Pattern(64 * 8 * 8, 1)));
        var kernel = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 2)));
        var delta = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 9)));
        _ = engine.Conv2D(input, kernel, 2, 1, 1);

        engine.TensorAddInPlace(kernel, delta);
        var after = engine.Conv2D(input, kernel, 2, 1, 1).ToArray();
        var fresh = engine.Conv2D(input, new Tensor<float>(KernelShape, new Vector<float>(kernel.ToArray())), 2, 1, 1).ToArray();
        Assert.Equal(fresh, after);
    }

    [Fact]
    public void TransposedKernelCache_ArrayRecycledByAnotherThread_IsNotServedStale()
    {
        var input = Pattern(64 * 8 * 8, 1);
        var second = Pattern(KernelLength, 3);
        var array = Pattern(KernelLength, 2);
        Im2ColGemm(input, array, new float[256 * 16]);

        // Another thread takes the array back and refills it, as a pool return and the next rent would.
        var other = new Thread(() =>
        {
            second.AsSpan().CopyTo(array);
            PooledArrayRecycling.Notify(array);
        });
        other.Start();
        other.Join();

        var after = new float[256 * 16];
        Im2ColGemm(input, array, after);
        var fresh = new float[256 * 16];
        Im2ColGemm(input, (float[])second.Clone(), fresh);
        Assert.Equal(fresh, after);
    }

    [Fact]
    public void TransposedKernelCache_KeepsAFixedWeightAcrossCalls()
    {
        // The invalidation must not cost the cache for a weight nobody writes: repeated calls reuse one entry.
        var cacheField = typeof(CpuEngine).GetField("_kernelTransposeCache", BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new MissingFieldException(nameof(CpuEngine), "_kernelTransposeCache");
        var cache = cacheField.GetValue(null) ?? throw new InvalidOperationException("No cache.");
        var tryGet = cache.GetType().GetMethod("TryGetValue") ?? throw new MissingMethodException("TryGetValue");
        object? Entry(float[] key)
        {
            var parameters = new object?[] { key, null };
            return (bool)(tryGet.Invoke(cache, parameters) ?? false) ? parameters[1] : null;
        }

        var input = Pattern(64 * 8 * 8, 1);
        var kernel = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 2)));
        var array = Backing(kernel);
        Im2ColGemm(input, array, new float[256 * 16]);
        var first = Entry(array);
        Assert.NotNull(first);
        for (int i = 0; i < 5; i++) Im2ColGemm(input, array, new float[256 * 16]);
        Assert.Same(first, Entry(array));
    }

    [Fact]
    public void FloatPackedBCache_PooledB_ChangedOffTheFingerprintSamples_IsNotServedStale()
    {
        // B [512, 512] samples every 256th element, so a change at index 1 is invisible to the fingerprint.
        const int m = 256, k = 512, n = 512;
        var engine = new CpuEngine();
        AutoTensorCache.Clear();
        try
        {
            var a = Pattern(m * k, 4);
            var first = Pattern(k * n, 5);
            var second = (float[])first.Clone();
            second[1] += 1f;
            var b1 = PooledCopy(engine, new[] { k, n }, first);
            var firstArray = Backing(b1);
            SimdGemm.SgemmWithCachedB(a, firstArray, new float[m * n], m, k, n);
            AutoTensorCache.Return(b1);

            var b2 = PooledCopy(engine, new[] { k, n }, second);
            Assert.Same(firstArray, Backing(b2));
            var pooled = new float[m * n];
            SimdGemm.SgemmWithCachedB(a, Backing(b2), pooled, m, k, n);
            var fresh = new float[m * n];
            SimdGemm.SgemmWithCachedB(a, (float[])second.Clone(), fresh, m, k, n);
            Assert.Equal(fresh, pooled);
        }
        finally
        {
            AutoTensorCache.Clear();
        }
    }

    [Fact]
    public void TransposedKernelCache_RebuildsOncePerUpdate()
    {
        // A training loop updates the weight once per step and reads it several times: one re-transpose per update.
        var input = Pattern(64 * 8 * 8, 1);
        var kernel = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 2)));
        var delta = new Tensor<float>(KernelShape, new Vector<float>(Pattern(KernelLength, 9)));
        var engine = new CpuEngine();
        Im2ColGemm(input, Backing(kernel), new float[256 * 16]);
        long before = SimdGemm.DerivedWeightBuildsOnThisThread;
        const int steps = 5;
        for (int step = 0; step < steps; step++)
        {
            engine.TensorAddInPlace(kernel, delta);
            Im2ColGemm(input, Backing(kernel), new float[256 * 16]);
            Im2ColGemm(input, Backing(kernel), new float[256 * 16]);
        }
        // Counted on this thread, so tests running in parallel do not add to it.
        Assert.Equal(steps, SimdGemm.DerivedWeightBuildsOnThisThread - before);
    }
}

/// <summary>
/// A compiled plan must follow its weights: one that shares its storage with a copy keeps sharing it until it is written,
/// and whatever a step computed ahead of time (packed, merged with a batch normalization, sparse, factored) is computed
/// again after a write. The reference is the eager engine on the same tensors.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class CompiledPlanFollowsWeightsTests
{
    private static readonly CpuEngine Engine = new();

    private static Tensor<T> Random<T>(int seed, params int[] shape)
    {
        var random = new Random(seed);
        var ops = MathHelper.GetNumericOperations<T>();
        int length = 1;
        foreach (int d in shape) length *= d;
        var values = new T[length];
        for (int i = 0; i < length; i++) values[i] = ops.FromDouble(random.NextDouble() * 2 - 1);
        return new Tensor<T>(values, shape);
    }

    private static CompiledInferencePlan<T> Compile<T>(Func<Tensor<T>> forward)
    {
        using var scope = GraphMode.Enable();
        return scope.CompileInference<T>(forward());
    }

    private static string[] StepNames<T>(CompiledInferencePlan<T> plan) => Array.ConvertAll(plan.Steps, step => step.OpName);

    private static void AssertSame<T>(T[] expected, T[] actual, double tolerance = 1e-4)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double e = Convert.ToDouble(expected[i]), a = Convert.ToDouble(actual[i]);
            Assert.True(Math.Abs(e - a) <= tolerance * (1 + Math.Abs(e)), $"[{i}] expected {e}, got {a}");
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void AWeightSharedWithACopy_IsReadWithoutDetachingIt(bool batched, bool vectorWasRead)
    {
        SharedWeight<float>(batched, vectorWasRead);
        SharedWeight<double>(batched, vectorWasRead);
    }

    private static void SharedWeight<T>(bool batched, bool vectorWasRead)
    {
        var input = batched ? Random<T>(1, 2, 3, 4) : Random<T>(1, 6, 4);
        var weight = Random<T>(2, 4, 5);
        if (vectorWasRead) _ = weight.DataVector; // training does this; it installs the write guard
        var copy = (Tensor<T>)weight.CloneShared();
        using var plan = Compile(() => Engine.TensorMatMul(input, weight));
        using var planOfCopy = Compile(() => Engine.TensorMatMul(input, copy));

        var before = Engine.TensorMatMul(input, weight).ToArray();
        AssertSame(before, plan.Execute().ToArray());
        AssertSame(before, planOfCopy.Execute().ToArray());
        Assert.True(weight.IsCowShared && copy.IsCowShared, "compiling or running a plan copied the weight");
        Assert.Same(weight.StorageIdentity, copy.StorageIdentity);

        weight.CopyFromArray(Random<T>(3, 4, 5).ToArray()); // gives the weight storage of its own
        var after = Engine.TensorMatMul(input, weight).ToArray();
        Assert.NotEqual(before, after);
        AssertSame(after, plan.Execute().ToArray());
        AssertSame(before, planOfCopy.Execute().ToArray());
        AssertSame(before, Engine.TensorMatMul(input, copy).ToArray());

        weight.CopyFromArray(Random<T>(4, 4, 5).ToArray()); // in place from here on
        AssertSame(Engine.TensorMatMul(input, weight).ToArray(), plan.Execute().ToArray());
        AssertSame(before, planOfCopy.Execute().ToArray());
    }

    [Fact]
    public void ACopyTakenAfterCompiling_IsNotChangedByTraining()
    {
        var input = Random<float>(1, 6, 4);
        var weight = Random<float>(2, 4, 5);
        using var plan = CompileTraining(input, weight, frozen: null);
        plan.Step();
        var copy = (Tensor<float>)weight.CloneShared();
        var kept = copy.ToArray();
        plan.Step();
        Assert.NotEqual(kept, weight.ToArray());
        Assert.Equal(kept, copy.ToArray());
    }

    [Fact]
    public void AFrozenSharedWeightInATrainingPlan_IsRead_AndAWriteToItIsReported()
    {
        var input = Random<float>(1, 2, 3, 4);
        var weight = Random<float>(2, 5, 5);
        var frozen = Random<float>(3, 4, 5);
        _ = frozen.DataVector;
        var copy = (Tensor<float>)frozen.CloneShared();
        var kept = copy.ToArray();
        using var plan = CompileTraining(input, weight, frozen);
        plan.Step();
        Assert.True(frozen.IsCowShared);

        frozen.CopyFromArray(Random<float>(4, 4, 5).ToArray());
        var error = Assert.Throws<InvalidOperationException>(() => { plan.Step(); });
        Assert.Contains("compile it again", error.Message);
        Assert.Equal(kept, copy.ToArray());
    }

    private static ICompiledTrainingPlan<float> CompileTraining(Tensor<float> input, Tensor<float> weight, Tensor<float>? frozen)
    {
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.EnableTraining(new[] { weight }))
        {
            var hidden = frozen is null ? input : Engine.TensorMatMul(input, frozen);
            var output = Engine.TensorMatMul(hidden, weight);
            var loss = Engine.ReduceSum(Engine.TensorMultiply(output, output), null);
            plan = scope.CompileTraining(new[] { weight }, loss);
        }
        plan.ConfigureOptimizer(OptimizerType.SGD, 0.01);
        return plan;
    }

    /// <summary>The ways a weight changes: an optimizer, the caller, and a loaded checkpoint.</summary>
    private static void Change(string how, Tensor<float> weight, float[] values)
    {
        switch (how)
        {
            case "optimizer":
                using (var plan = CompileTraining(Random<float>(9, 3, weight._shape[0]), weight, frozen: null)) plan.Step();
                break;
            case "span": values.AsSpan().CopyTo(weight.AsWritableSpan()); break;
            case "indexer": for (int i = 0; i < values.Length; i++) weight[i] = values[i]; break;
            case "vector": values.AsSpan().CopyTo(weight.DataVector.AsWritableSpan()); break;
            case "copy": weight.CopyFromArray(values); break;
            case "newStorage": weight.RebindStorageFrom(new Tensor<float>(values, (int[])weight._shape.Clone())); break;
            default: throw new ArgumentOutOfRangeException(nameof(how), how, null);
        }
    }

    private static void FollowsEveryChange(string how, Tensor<float> weight, Func<Tensor<float>> forward, Func<int, float[]> values,
        string? stepName = null, double tolerance = 1e-4)
    {
        using var plan = Compile(forward);
        if (stepName is not null) Assert.Contains(stepName, StepNames(plan));
        AssertSame(forward().ToArray(), plan.Execute().ToArray(), tolerance);
        for (int round = 1; round <= 3; round++) // more than one: each change must be noticed, not only the first
        {
            var before = plan.Execute().ToArray();
            Change(how, weight, values(round));
            var expected = forward().ToArray();
            Assert.NotEqual(before, expected);
            AssertSame(expected, plan.Execute().ToArray(), tolerance);
            AssertSame(expected, plan.Execute().ToArray(), tolerance);
        }
    }

    [Theory]
    [InlineData("optimizer")]
    [InlineData("span")]
    [InlineData("indexer")]
    [InlineData("vector")]
    [InlineData("copy")]
    [InlineData("newStorage")]
    public void APackedMatrix_FollowsTheWeight(string how)
    {
        var input = Random<float>(1, 64, 128);
        var weight = Random<float>(2, 128, 96);
        FollowsEveryChange(how, weight, () => Engine.TensorMatMul(input, weight), round => Random<float>(10 + round, 128, 96).ToArray());
    }

    /// <summary>The caller keeps the array the tensor uses, writes to it after the plan ran and reports the write.</summary>
    [Theory]
    [InlineData("constructor", false)]
    [InlineData("constructor", true)]
    [InlineData("memory", false)]
    [InlineData("memory", true)]
    [InlineData("wrap", false)]
    [InlineData("wrap", true)]
    public void AReportedWriteToTheCallersArray_ReachesEagerCallsAndPlans(string source, bool batched)
    {
        var input = batched ? Random<float>(1, 2, 24, 64) : Random<float>(1, 48, 64);
        int[] shape = { 64, 56 };
        var array = Random<float>(2, shape).ToArray();
        var weight = source switch
        {
            "constructor" => new Tensor<float>(array, shape),
            "memory" => Tensor<float>.FromMemory(array, shape),
            _ => new Tensor<float>(shape, Vector<float>.Wrap(array)),
        };
        using var plan = Compile(() => Engine.TensorMatMul(input, weight));
        for (int round = 0; round < 3; round++)
        {
            Random<float>(20 + round, shape).ToArray().CopyTo(array, 0);
            weight.MarkModified();
            var expected = Engine.TensorMatMul(input, new Tensor<float>((float[])array.Clone(), shape)).ToArray();
            for (int run = 0; run < 2; run++)
            {
                AssertSame(expected, Engine.TensorMatMul(input, weight).ToArray());
                AssertSame(expected, plan.Execute().ToArray());
            }
        }
    }

    /// <summary>A vector over memory without an array skips the array's version check, not the tensor's notification.</summary>
    [Fact]
    public void AnElementWriteOverNativeMemory_ReachesEagerCallsAndPlans()
    {
        int[] shape = { 64, 56 };
        using var memory = new NativeFloats(64 * 56);
        Random<float>(2, shape).ToArray().CopyTo(memory.GetSpan());
        var weight = Tensor<float>.FromMemory(memory.Memory, shape);
        var input = Random<float>(1, 48, 64);
        using var plan = Compile(() => Engine.TensorMatMul(input, weight));
        for (int round = 0; round < 3; round++)
        {
            plan.Execute();
            for (int i = 0; i < weight.Length; i++) weight.DataVector[i] = i % 7 - round;
            var expected = Engine.TensorMatMul(input, new Tensor<float>(weight.ToArray(), shape)).ToArray();
            AssertSame(expected, Engine.TensorMatMul(input, weight).ToArray());
            AssertSame(expected, plan.Execute().ToArray());
        }
    }

    private sealed unsafe class NativeFloats : System.Buffers.MemoryManager<float>
    {
        private readonly int _length;
        private IntPtr _address;
        internal NativeFloats(int length)
        {
            _length = length;
            _address = System.Runtime.InteropServices.Marshal.AllocHGlobal(length * sizeof(float));
        }
        public override Span<float> GetSpan() => new((void*)_address, _length);
        public override System.Buffers.MemoryHandle Pin(int elementIndex = 0) => new((float*)_address + elementIndex);
        public override void Unpin() { }
        protected override void Dispose(bool disposing)
        {
            System.Runtime.InteropServices.Marshal.FreeHGlobal(_address);
            _address = IntPtr.Zero;
        }
    }

    [Theory]
    [InlineData("optimizer")]
    [InlineData("span")]
    [InlineData("copy")]
    [InlineData("newStorage")]
    public void ASparseWeight_FollowsTheWeight(string how)
    {
        var input = Random<float>(1, 6, 16);
        float[] Sparse(int round)
        {
            var values = new float[16 * 12];
            values[round] = 1 + round;
            values[40 + round] = -2;
            return values;
        }
        var weight = new Tensor<float>(Sparse(0), new[] { 16, 12 });
        FollowsEveryChange(how, weight, () => Engine.TensorMatMul(input, weight), Sparse);
    }

    /// <summary>
    /// Adds steps, because the passes only run in plans of at least eight. The sine keeps the others from being merged
    /// into a single step beforehand.
    /// </summary>
    private static Tensor<float> Lengthen(Tensor<float> h)
    {
        for (int i = 0; i < 7; i++) h = Engine.TensorMultiplyScalar(Engine.TensorSin(Engine.Tanh(h)), 1.5f);
        return h;
    }

    [Theory]
    [InlineData("kernel", "span")]
    [InlineData("kernel", "copy")]
    [InlineData("kernel", "newStorage")]
    [InlineData("scale", "span")]
    [InlineData("shift", "indexer")]
    [InlineData("mean", "copy")]
    [InlineData("variance", "vector")]
    public void AConvolutionMergedWithItsBatchNorm_FollowsEverySource(string source, string how)
    {
        var input = Random<float>(1, 2, 3, 8, 8);
        var kernel = Random<float>(2, 4, 3, 3, 3);
        Tensor<float> scale = Random<float>(3, 4), shift = Random<float>(4, 4), mean = Random<float>(5, 4);
        float[] Variance(int round) => new[] { 0.5f + round, 1f + round, 1.5f + round, 2f + round };
        var variance = new Tensor<float>(Variance(0), new[] { 4 });
        var changed = source switch { "kernel" => kernel, "scale" => scale, "shift" => shift, "mean" => mean, _ => variance };
        Tensor<float> Forward()
        {
            var h = Engine.BatchNormInference(Engine.Conv2D(input, kernel, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
                scale, shift, mean, variance, 1e-5);
            return Lengthen(h);
        }
        FollowsEveryChange(how, changed, Forward,
            round => source == "variance" ? Variance(round) : Random<float>(20 + round, changed._shape).ToArray(),
            stepName: "FusedConvBnReLU");
    }

    [Theory]
    [InlineData("span")]
    [InlineData("copy")]
    [InlineData("newStorage")]
    public void AFactoredMatrix_FollowsTheWeight(string how)
    {
        var input = Random<float>(1, 6, 40);
        float[] LowRank(int round) => Engine.TensorMatMul(Random<float>(30 + round, 40, 2), Random<float>(50 + round, 2, 36)).ToArray();
        var weight = new Tensor<float>(LowRank(0), new[] { 40, 36 });
        Tensor<float> Forward()
        {
            var h = Engine.TensorMatMul(input, weight);
            return Lengthen(h);
        }
        AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(
            new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { EnableSpectralDecomposition = true });
        try
        {
            FollowsEveryChange(how, weight, Forward, LowRank, stepName: "SpectralMatMul", tolerance: 1e-3);
        }
        finally { AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(null); }
    }

    [Theory]
    [InlineData("FusedTwoLayer")]
    [InlineData("FlashAttention")]
    [InlineData("SpectralMatMul")]
    [InlineData("MixedPrecision")]
    public void ARewrittenPlan_DoesNotDetachASharedWeight(string pass)
    {
        var input = Random<float>(1, 6, 40);
        var first = pass == "SpectralMatMul"
            ? new Tensor<float>(Engine.TensorMatMul(Random<float>(2, 40, 2), Random<float>(3, 2, 36)).ToArray(), new[] { 40, 36 })
            : Random<float>(2, pass == "FlashAttention" ? 7 : 40, pass == "FlashAttention" ? 40 : 36);
        var second = Random<float>(4, pass == "FlashAttention" ? 7 : 36, 12);
        _ = first.DataVector; // training does this; a write through a shared weight then throws
        _ = second.DataVector;
        Tensor<float> firstCopy = (Tensor<float>)first.CloneShared(), secondCopy = (Tensor<float>)second.CloneShared();
        Tensor<float> Forward()
        {
            Tensor<float> h;
            if (pass == "FlashAttention")
            {
                var scores = Engine.TensorMultiplyScalar(Engine.TensorMatMul(input, Engine.TensorTranspose(first)), (float)(1 / Math.Sqrt(40)));
                h = Engine.TensorMatMul(Engine.Softmax(scores, -1), second);
            }
            else
            {
                h = Engine.TensorMatMul(Engine.ReLU(Engine.TensorMatMul(input, first)), second);
            }
            return Lengthen(h);
        }

        AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions
        {
            EnableDataflowFusion = pass == "FusedTwoLayer",
            EnableSpectralDecomposition = pass == "SpectralMatMul",
            EnableMixedPrecision = pass == "MixedPrecision",
        });
        try
        {
            // The first traced operand in attention is the key being transposed. Without an
            // explicit input the compiler treats that weight as the writable SetInputs slot.
            using var scope = GraphMode.Enable();
            using var plan = scope.CompileInference(Forward(), input);
            if (pass != "MixedPrecision") Assert.Contains(pass, StepNames(plan)); // that pass keeps the step names
            for (int run = 0; run < 2; run++) AssertSame(Forward().ToArray(), plan.Execute().ToArray(), 2e-2);
        }
        finally { AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(null); }

        Assert.True(first.IsCowShared && second.IsCowShared, "the plan copied a weight it only reads");
        Assert.Same(first.StorageIdentity, firstCopy.StorageIdentity);
        Assert.Same(second.StorageIdentity, secondCopy.StorageIdentity);
    }

    /// <summary>
    /// A plan compiled without naming its input takes the first tensor its steps read, here the key weight, as the
    /// replaceable one. Its results must still follow every write to the weights and to the real input, and the copy
    /// that shared the weights' storage must keep its values.
    /// </summary>
    [Theory]
    [InlineData("span")]
    [InlineData("copy")]
    [InlineData("newStorage")]
    public void APlanWithoutANamedInput_FollowsWeightsAndInput(string how)
    {
        Tensor<float> input = Random<float>(1, 6, 40), key = Random<float>(2, 7, 40), value = Random<float>(4, 7, 12);
        Tensor<float> keyCopy = (Tensor<float>)key.CloneShared(), valueCopy = (Tensor<float>)value.CloneShared();
        float[] keyBefore = key.ToArray(), valueBefore = value.ToArray();
        Tensor<float> Forward()
        {
            var scores = Engine.TensorMultiplyScalar(Engine.TensorMatMul(input, Engine.TensorTranspose(key)), 0.158113883f);
            return Lengthen(Engine.TensorMatMul(Engine.Softmax(scores, -1), value));
        }

        using var plan = Compile(Forward);
        Assert.Contains("FlashAttention", StepNames(plan));
        AssertSame(Forward().ToArray(), plan.Execute().ToArray(), 1e-3);
        int seed = 100;
        foreach (var changed in new[] { key, input, value, key })
        {
            var before = Forward().ToArray();
            Change(how, changed, Random<float>(seed++, changed._shape).ToArray());
            var expected = Forward().ToArray();
            Assert.NotEqual(before, expected);
            for (int run = 0; run < 2; run++) AssertSame(expected, plan.Execute().ToArray(), 1e-3);
        }
        Assert.Equal(keyBefore, keyCopy.ToArray());
        Assert.Equal(valueBefore, valueCopy.ToArray());
    }

    /// <summary>
    /// The attention kernel must compute what the steps it replaces compute: with their scale and value width, and
    /// only when nothing else reads the scores or the weights.
    /// </summary>
    [Theory]
    [InlineData(40, 0.158113883f, -1, false, true)]
    [InlineData(12, 0.158113883f, -1, false, true)]
    [InlineData(56, 0.158113883f, -1, false, true)] // wider than the keys
    [InlineData(40, 1f, -1, false, true)] // no scaling step
    [InlineData(40, 0.5f, -1, false, true)]
    [InlineData(40, 0.5f, 0, false, false)] // normalized over the queries
    [InlineData(40, 0.5f, -1, true, false)] // the weights are used again
    public void FusedAttention_ComputesWhatTheStepsCompute(int valueDim, float scale, int axis, bool weightsReadAgain, bool fused)
    {
        var query = Random<float>(1, 35, 40); // more rows than one tile
        var key = Random<float>(2, 37, 40);
        Tensor<float> value = Random<float>(3, 37, valueDim), otherValue = Random<float>(4, 37, valueDim);
        Tensor<float> Forward()
        {
            var scores = Engine.TensorMatMul(query, Engine.TensorTranspose(key));
            if (scale != 1f) scores = Engine.TensorMultiplyScalar(scores, scale);
            var weights = Engine.Softmax(scores, axis);
            var h = Engine.TensorMatMul(weights, value);
            if (weightsReadAgain) h = Engine.TensorAdd(h, Engine.TensorMatMul(weights, otherValue));
            return Lengthen(h);
        }

        using var plan = Compile(Forward);
        Assert.Equal(fused, StepNames(plan).Contains("FlashAttention"));
        for (int run = 0; run < 2; run++) AssertSame(Forward().ToArray(), plan.Execute().ToArray(), 1e-3);
    }

    /// <summary>
    /// The storage of computed queries and keys is reused by later steps, which the attention kernel must not overwrite
    /// before it has read them.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void AttentionOverProjections_MatchesTheSteps(bool projectKeys, bool projectValues)
    {
        var input = Random<float>(1, 24, 40);
        Tensor<float> wq = Random<float>(2, 40, 32), wk = Random<float>(3, 40, 32), wv = Random<float>(4, 40, 32);
        Tensor<float> keys = Random<float>(5, 24, 32), values = Random<float>(6, 24, 32);
        Tensor<float> Forward()
        {
            var k = projectKeys ? Engine.TensorMatMul(input, wk) : keys;
            var v = projectValues ? Engine.TensorMatMul(input, wv) : values;
            var q = Engine.TensorMatMul(input, wq);
            var scores = Engine.TensorMatMul(q, Engine.TensorTranspose(k));
            var weights = Engine.Softmax(Engine.TensorMultiplyScalar(scores, 0.176776695f), -1);
            return Lengthen(Engine.TensorMatMul(weights, v));
        }

        using var plan = Compile(Forward);
        for (int run = 0; run < 2; run++) AssertSame(Forward().ToArray(), plan.Execute().ToArray(), 1e-3);
    }

    /// <summary>
    /// Two threads that share a plan already overwrite each other's result, but the first run after a weight got other
    /// storage must not free the arrays the other thread is computing with.
    /// </summary>
    [Fact]
    public void TwoThreadsRunningAPlanWhoseWeightWasReplaced_LeaveItUsable()
    {
        var input = Random<float>(1, 48, 64);
        var weight = Random<float>(2, 64, 56);
        using var plan = Compile(() => Engine.ReLU(Engine.TensorMatMul(input, weight)));
        for (int round = 0; round < 50; round++)
        {
            using var copy = (Tensor<float>)weight.CloneShared();
            weight.CopyFromArray(Random<float>(100 + round, 64, 56).ToArray()); // new storage
            Exception? failure = null;
            var threads = new Thread[2];
            for (int i = 0; i < threads.Length; i++)
            {
                threads[i] = new Thread(() =>
                {
                    try { for (int run = 0; run < 5; run++) plan.Execute(); }
                    catch (Exception e) { Volatile.Write(ref failure, e); }
                });
            }
            foreach (var thread in threads) thread.Start();
            foreach (var thread in threads) thread.Join();
            Assert.True(failure is null, failure?.ToString());
            AssertSame(Engine.ReLU(Engine.TensorMatMul(input, weight)).ToArray(), plan.Execute().ToArray());
        }
    }
}
