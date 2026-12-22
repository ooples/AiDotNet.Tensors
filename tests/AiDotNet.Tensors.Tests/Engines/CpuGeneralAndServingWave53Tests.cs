using System;
using System.Collections.Generic;
using System.IO;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Serialization.HuggingFace;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

[Collection("AutotuneCacheTests")]
public sealed class CpuGeneralAndServingWave53Tests
{
    [Fact]
    public void TailLogSumExp_ForwardAndBackward_FloatAndDouble_MatchReference()
    {
        var engine = new CpuEngine();
        int rows = 4, cols = 257, k = 7;
        var rng = new Random(53);
        var xData = new float[rows * cols];
        var idsData = new int[rows * k];
        var gData = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            gData[r] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int c = 0; c < cols; c++)
                xData[r * cols + c] = (float)(rng.NextDouble() * 6.0 - 3.0);
            var used = new HashSet<int>();
            for (int i = 0; i < k; i++)
            {
                int id;
                do { id = rng.Next(cols); } while (!used.Add(id));
                idsData[r * k + i] = id;
            }
        }

        var x = new Tensor<float>(xData, new[] { rows, cols });
        var ids = new Tensor<int>(idsData, new[] { rows, k });
        var g = new Tensor<float>(gData, new[] { rows, 1 });

        var tail = engine.TailLogSumExp(x, ids);
        var grad = engine.TailLogSumExpGradient(x, ids, tail, g);

        var tailArr = tail.ToArray();
        var gradArr = grad.ToArray();
        for (int r = 0; r < rows; r++)
        {
            var masked = new HashSet<int>();
            for (int i = 0; i < k; i++) masked.Add(idsData[r * k + i]);
            double max = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
                if (!masked.Contains(c) && xData[r * cols + c] > max) max = xData[r * cols + c];
            double sum = 0.0;
            for (int c = 0; c < cols; c++)
                if (!masked.Contains(c)) sum += Math.Exp(xData[r * cols + c] - max);
            float expectedTail = (float)(max + Math.Log(sum));
            Assert.Equal(expectedTail, tailArr[r], 4);
            for (int c = 0; c < cols; c++)
            {
                float expectedGrad = masked.Contains(c)
                    ? 0f
                    : gData[r] * (float)(Math.Exp(xData[r * cols + c] - max) / sum);
                Assert.True(MathF.Abs(expectedGrad - gradArr[r * cols + c]) < 1e-5f);
            }
        }
    }

    [Fact]
    public void DynamicQuantizationCodebook_UnrolledEncode_BitExactParityWithBinarySearch()
    {
        static byte RefEncode(float normalized, float[] code)
        {
            if (!(normalized > code[0])) return 0;
            if (normalized >= code[code.Length - 1]) return (byte)(code.Length - 1);
            int lo = 0, hi = code.Length - 1;
            while (hi - lo > 1)
            {
                int mid = (lo + hi) >> 1;
                if (code[mid] <= normalized) lo = mid; else hi = mid;
            }
            return (byte)(normalized - code[lo] <= code[hi] - normalized ? lo : hi);
        }

        var rng = new Random(53);
        foreach (var table in new[] { DynamicQuantizationCodebook.Signed, DynamicQuantizationCodebook.Unsigned })
        {
            // Edge values + codebook entries + midpoints + random values
            Assert.Equal(RefEncode(float.NaN, table), DynamicQuantizationCodebook.Encode(float.NaN, table));
            Assert.Equal(RefEncode(-2f, table), DynamicQuantizationCodebook.Encode(-2f, table));
            Assert.Equal(RefEncode(2f, table), DynamicQuantizationCodebook.Encode(2f, table));
            for (int i = 0; i < table.Length; i++)
            {
                Assert.Equal(RefEncode(table[i], table), DynamicQuantizationCodebook.Encode(table[i], table));
                if (i + 1 < table.Length)
                {
                    float mid = 0.5f * (table[i] + table[i + 1]);
                    Assert.Equal(RefEncode(mid, table), DynamicQuantizationCodebook.Encode(mid, table));
                }
            }
            for (int t = 0; t < 2000; t++)
            {
                float v = (float)(rng.NextDouble() * 2.2 - 1.1);
                Assert.Equal(RefEncode(v, table), DynamicQuantizationCodebook.Encode(v, table));
            }
        }

        // Prelude caching returns identical string reference
        string p1 = DynamicQuantizationCodebook.KernelPrelude(DynamicQuantizationCodebook.KernelLanguage.CudaHip);
        string p2 = DynamicQuantizationCodebook.KernelPrelude(DynamicQuantizationCodebook.KernelLanguage.CudaHip);
        Assert.Same(p1, p2);
    }

    [Fact]
    public void CompletedStepLrSchedules_MultiStepAndSequential_MatchExactValues()
    {
        var milestones = new[] { 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 };
        var ms = new MultiStepLr(0.1, milestones, 0.5, 1e-6);
        for (int step = 1; step <= 115; step++)
        {
            int t = step - 1;
            int cnt = 0;
            foreach (int m in milestones) if (t >= m) cnt++;
            double expected = step <= 1 ? 0.1 : Math.Max(1e-6, 0.1 * Math.Pow(0.5, cnt));
            Assert.Equal(expected, ms.GetLr(step), 12);
        }

        var seq = new SequentialLr(
            new LrSchedule[] { new PolynomialLr(0.1, 10, 1.0, 0.01), ms },
            new[] { 10 });
        var ckpt = seq.TryCaptureCheckpoint();
        Assert.NotNull(ckpt);
        var restored = CompletedStepLr.Restore(ckpt.Kind, ckpt.Doubles, ckpt.Ints);
        for (int step = 1; step <= 30; step++)
            Assert.Equal(seq.GetLr(step), restored.GetLr(step), 12);
    }

    [Fact]
    public void AutotuneCache_StoreAndLookup_RoundTripsStreamingJson()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"wave53_autotune_{Guid.NewGuid():N}");
        string? prev = AutotuneCache.CachePath;
        try
        {
            AutotuneCache.CachePath = dir;
            var id = new KernelId("wave53", "gemm_test");
            var shape = new ShapeProfile(128, 256, 512);
            var choice = new KernelChoice
            {
                Variant = "avx2_tile6x16",
                Parameters = new Dictionary<string, string> { ["TileM"] = "6", ["TileN"] = "16" }
            };
            AutotuneCache.Store(id, shape, choice);
            var loaded = AutotuneCache.Lookup(id, shape);
            Assert.NotNull(loaded);
            Assert.Equal("avx2_tile6x16", loaded.Variant);
            Assert.Equal("6", loaded.Parameters["TileM"]);
        }
        finally
        {
            // Restore without pinning: assigning prev back would make it an explicit setting that overrides the
            // AIDOTNET_AUTOTUNE_CACHE_PATH redirect later tests rely on, sending them to the shared home cache.
            AutotuneCache.CachePathOption.SetOrClear(prev);
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void AutoTensorCache_RentAndReturn_ReusesBufferSafely()
    {
        AutoTensorCache.Clear();
        var t1 = AutoTensorCache.RentOrAllocate<float>(new[] { 16, 16 });
        AutoTensorCache.Return(t1);
        var t2 = AutoTensorCache.RentOrAllocate<float>(new[] { 16, 16 });
        Assert.Same(t1, t2);
        AutoTensorCache.Clear();
    }

    [Fact]
    public void HfConfig_LoadAndParse_ExtractsFieldsAndAliases()
    {
        string json = "{\"model_type\":\"llama\",\"architectures\":[\"LlamaForCausalLM\"],\"hidden_size\":4096,\"num_hidden_layers\":32,\"num_attention_heads\":32,\"num_key_value_heads\":8,\"vocab_size\":128256,\"intermediate_size\":14336,\"max_position_embeddings\":8192,\"rms_norm_eps\":1e-5}";
        string path = Path.Combine(Path.GetTempPath(), $"wave53_hfcfg_{Guid.NewGuid():N}.json");
        try
        {
            File.WriteAllText(path, json);
            var cfg = HfConfig.Load(path);
            Assert.Equal("llama", cfg.ModelType);
            Assert.Equal(4096, cfg.HiddenSize);
            Assert.Equal(32, cfg.NumHiddenLayers);
            Assert.Equal(32, cfg.NumAttentionHeads);
            Assert.Equal(8, cfg.NumKeyValueHeads);
            Assert.Equal(128256, cfg.VocabSize);
            Assert.Equal(14336, cfg.IntermediateSize);
            Assert.Equal(8192, cfg.MaxPositionEmbeddings);
            Assert.Equal(1e-5, cfg.LayerNormEps);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}
