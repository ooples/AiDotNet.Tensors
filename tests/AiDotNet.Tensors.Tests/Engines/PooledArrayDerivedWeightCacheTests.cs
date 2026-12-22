using System;
using System.Reflection;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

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
        long before = SimdGemm.DerivedWeightBuilds;
        const int steps = 5;
        for (int step = 0; step < steps; step++)
        {
            engine.TensorAddInPlace(kernel, delta);
            Im2ColGemm(input, Backing(kernel), new float[256 * 16]);
            Im2ColGemm(input, Backing(kernel), new float[256 * 16]);
        }
        // Other tests may build concurrently in this process, so the bound is checked from below by the stale-value
        // tests and from above here.
        Assert.InRange(SimdGemm.DerivedWeightBuilds - before, steps, steps * 2);
    }
}
