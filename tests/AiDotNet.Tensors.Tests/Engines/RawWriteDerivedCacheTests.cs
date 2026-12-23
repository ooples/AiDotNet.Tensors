using System;
using System.Reflection;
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
