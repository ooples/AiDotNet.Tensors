using System;
using System.IO;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// <see cref="WeightRegistry.PromoteToWritableStore{T}"/> moves one weight at a time out of a read-only reduced-precision
/// inference store into the writable lossless store under the same handle. A caller that promotes a model weight by
/// weight never holds more than one decoded weight outside the pool, the values read back are the ones the reduced
/// encoding decoded, later writes are kept across eviction, and the process-wide training hint is left alone.
/// </summary>
[Collection("WeightRegistry")]
public class StreamingStorePromotionTests
{
    private const int Weights = 8, Elements = 4096;            // 16 KiB of float per weight

    private static float Value(int i, int salt) => ((i * 7 + salt) % 17 - 8) / 64f;   // exact in bf16 and int8

    private static string Configure(StreamingStoreDtype dtype)
    {
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-promote-{Guid.NewGuid():N}");
        WeightRegistry.Configure(new GpuOffloadOptions
        {
            StreamingBackingStorePath = dir,
            StreamingPoolMaxResidentBytes = 2L * Elements * sizeof(float),   // room for two weights
            StreamingStoreDtype = dtype,
        });
        WeightRegistry.SetStreamingExecutionTraining(false);
        return dir;
    }

    private static void Cleanup(string dir)
    {
        WeightRegistry.SetStreamingExecutionTraining(null);
        WeightRegistry.Reset();
        if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
    }

    [Theory]
    [InlineData(StreamingStoreDtype.Bf16)]
    [InlineData(StreamingStoreDtype.Int8)]
    public void Promoting_weight_by_weight_keeps_values_accepts_writes_and_releases_each_weight(StreamingStoreDtype dtype)
    {
        var dir = Configure(dtype);
        try
        {
            var weights = new Tensor<float>[Weights];
            var decoded = new float[Weights][];
            for (int w = 0; w < Weights; w++)
            {
                var t = new Tensor<float>(new[] { Elements });
                for (int i = 0; i < Elements; i++) t.SetFlat(i, Value(i, w));
                t.Lifetime = WeightLifetime.Streaming;
                WeightRegistry.RegisterWeight(t);
                Assert.NotEqual(StreamingEncoding.Native, t.StreamingStoreEncoding);
                Assert.NotEqual(StreamingEncoding.Lossless, t.StreamingStoreEncoding);
                weights[w] = t;

                // What the reduced-precision store decodes to, read in inference mode.
                WeightRegistry.Materialize(t);
                decoded[w] = new float[Elements];
                for (int i = 0; i < Elements; i++) decoded[w][i] = t.GetFlat(i);
                WeightRegistry.ReleaseToPool(t);
            }

            for (int w = 0; w < Weights; w++)
            {
                WeightRegistry.PromoteToWritableStore(weights[w]);
                Assert.Equal(StreamingEncoding.Lossless, weights[w].StreamingStoreEncoding);
                // Released back to the pool: the promotion does not leave the decoded weight resident.
                Assert.Equal(0, weights[w].DataVector.Length);
                Assert.True(WeightRegistry.CurrentStreamingPool?.ResidentBytes <= 2L * Elements * sizeof(float) + Elements * sizeof(float),
                    $"resident {WeightRegistry.CurrentStreamingPool?.ResidentBytes} bytes after promoting weight {w}");
            }

            // The global inference hint is unchanged.
            Assert.False(WeightRegistry.StreamingExecutionTraining);

            for (int w = 0; w < Weights; w++)
            {
                var t = weights[w];
                WeightRegistry.Materialize(t);
                for (int i = 0; i < Elements; i++) Assert.Equal(decoded[w][i], t.GetFlat(i));
                for (int i = 0; i < Elements; i++) t.SetFlat(i, Value(i, w + 100) * 3f);
                WeightRegistry.ReleaseToPool(t);
            }

            for (int w = 0; w < Weights; w++)
            {
                var t = weights[w];
                WeightRegistry.Materialize(t);
                for (int i = 0; i < Elements; i++) Assert.Equal(Value(i, w + 100) * 3f, t.GetFlat(i));
                WeightRegistry.ReleaseToPool(t);
            }

            GC.KeepAlive(weights);
        }
        finally { Cleanup(dir); }
    }

    [Fact]
    public void A_native_or_unregistered_weight_is_left_as_it_is()
    {
        var dir = Configure(StreamingStoreDtype.FullPrecision);
        try
        {
            var plain = new Tensor<float>(new[] { 4 });
            WeightRegistry.PromoteToWritableStore(plain);
            Assert.Equal(-1L, plain.StreamingPoolHandle);

            var native = new Tensor<float>(new[] { 4 });
            native.Lifetime = WeightLifetime.Streaming;
            WeightRegistry.RegisterWeight(native);
            WeightRegistry.PromoteToWritableStore(native);
            Assert.Equal(StreamingEncoding.Native, native.StreamingStoreEncoding);
        }
        finally { Cleanup(dir); }
    }

    [Fact]
    public void The_pool_publishes_a_replacement_before_it_pages_other_entries_out()
    {
        // Promotion sets the weight's encoding in this callback. It must run once the lossless bytes are installed and
        // before the budget check pages anything out, so a failure while paging out cannot leave lossless bytes behind
        // a reduced-precision encoding.
        const int entryBytes = 1024;
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-promote-pool-{Guid.NewGuid():N}");
        try
        {
            using (var pool = new StreamingTensorPool(new GpuOffloadOptions
            {
                StreamingPoolMaxResidentBytes = 2L * entryBytes,
                StreamingBackingStorePath = dir,
            }))
            {
                long first = pool.Register(new byte[entryBytes]);
                long second = pool.Register(new byte[entryBytes]);
                var replacement = new byte[2 * entryBytes];   // over budget once installed, so a page-out follows
                for (int j = 0; j < replacement.Length; j++) replacement[j] = (byte)(j * 13 + 1);

                int calls = 0;
                long residentAtCallback = -1;
                pool.ReplaceEntryData(first, replacement, () => { calls++; residentAtCallback = pool.ResidentBytes; });

                Assert.Equal(1, calls);
                Assert.True(residentAtCallback > pool.MaxResidentBytes, $"{residentAtCallback} resident at the callback: the page-out ran first.");
                Assert.True(pool.ResidentBytes <= pool.MaxResidentBytes, $"{pool.ResidentBytes} resident after the page-out.");
                Assert.Equal(replacement, pool.Rehydrate(first).ToArray());
                Assert.Equal(new byte[entryBytes], pool.Rehydrate(second).ToArray());

                pool.ReplaceEntryData(first + second + 1000, new byte[4], () => calls++);
                Assert.Equal(1, calls);   // an unknown handle installs nothing, so nothing is published
            }
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }
}
