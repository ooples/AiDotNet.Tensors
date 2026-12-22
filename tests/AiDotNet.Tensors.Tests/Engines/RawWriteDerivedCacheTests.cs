using System;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Every way of writing a tensor's backing memory must invalidate the forms cached from it (transposed convolution
/// kernels, packed GEMM panels), which are keyed by the array's identity: raw arrays, spans and memories, writes through
/// the shared vector, and device downloads.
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
}
