using System;
using System.IO;
using AiDotNet.Tensors.Licensing;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Serialization.HuggingFace;
using AiDotNet.Tensors.Serialization.Safetensors;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave52Tests
{
    [Fact]
    public void HFStateDictMapper_ForwardAndReverse_RoundTripsPresets()
    {
        var llama = HFStateDictMapper.Get("LLAMA");
        string hfName = "model.layers.12.self_attn.q_proj.weight";
        string aidn = HFStateDictMapper.ApplyForward(hfName, llama);
        Assert.Equal("layers[12].attention.q.weight", aidn);
        string back = HFStateDictMapper.ApplyReverse(aidn, llama);
        Assert.Equal(hfName, back);

        var vit = HFStateDictMapper.Get("VIT");
        string vitPos = "vit.embeddings.position_embeddings";
        Assert.Equal("pos_embed", HFStateDictMapper.ApplyForward(vitPos, vit));
        Assert.Equal(vitPos, HFStateDictMapper.ApplyReverse("pos_embed", vit));
        // Unrelated name containing substring must not match anchored rule
        Assert.Equal("custom.pos_embed.extra", HFStateDictMapper.ApplyReverse("custom.pos_embed.extra", vit));

        var bert = HFStateDictMapper.Get("BERT");
        string bertHf = "bert.encoder.layer.5.attention.self.query.bias";
        string bertAidn = HFStateDictMapper.ApplyForward(bertHf, bert);
        Assert.Equal(bertHf, HFStateDictMapper.ApplyReverse(bertAidn, bert));
    }

    [Fact]
    public void SafetensorsSparseExtensions_CooAndCsr_RoundTrip()
    {
        using var scope = PersistenceGuard.InternalOperation();
        var rows = new[] { 0, 1, 2, 3 };
        var cols = new[] { 1, 2, 3, 0 };
        var vals = new[] { 1.5f, -2.5f, 3.25f, 4.0f };
        var coo = new SparseTensor<float>(4, 4, rows, cols, vals);
        var csr = SparseTensor<float>.FromCsr(4, 4, new[] { 0, 1, 2, 3, 4 }, cols, vals);

        using var ms = new MemoryStream();
        using (var w = SafetensorsWriter.ToStream(ms))
        {
            w.AddSparse("layer.coo", coo);
            w.AddSparse("layer.csr", csr);
            w.Save();
        }

        ms.Position = 0;
        using var r = SafetensorsReader.FromStream(ms);
        var loadedCoo = r.ReadSparse<float>("layer.coo");
        Assert.Equal(SparseStorageFormat.Coo, loadedCoo.Format);
        Assert.Equal(rows, loadedCoo.RowIndices);
        Assert.Equal(cols, loadedCoo.ColumnIndices);
        Assert.Equal(vals, loadedCoo.DataVector.ToArray());

        var loadedCsr = r.ReadSparse<float>("layer.csr");
        Assert.Equal(SparseStorageFormat.Csr, loadedCsr.Format);
        Assert.Equal(new[] { 0, 1, 2, 3, 4 }, loadedCsr.RowPointers);
        Assert.Equal(cols, loadedCsr.ColumnIndices);
        Assert.Equal(vals, loadedCsr.DataVector.ToArray());
    }

#if NET5_0_OR_GREATER
    [Fact]
    public void TensorView_GetFlatAndCopyTo_MatchesStrided2DAnd3D()
    {
        // 2D transposed view: shape [32, 64] transposed to [64, 32] with strides [1, 64]
        var data2d = new float[32 * 64];
        for (int i = 0; i < data2d.Length; i++) data2d[i] = i * 0.5f;
        var view2d = new TensorView<float>(data2d, new[] { 64, 32 }, new[] { 1, 64 }, 0, 64 * 32);

        var dst2d = new float[64 * 32];
        view2d.CopyTo(dst2d);
        for (int r = 0; r < 64; r++)
        {
            for (int c = 0; c < 32; c++)
            {
                float expected = data2d[c * 64 + r];
                Assert.Equal(expected, view2d.GetFlat(r * 32 + c));
                Assert.Equal(expected, dst2d[r * 32 + c]);
            }
        }

        // 3D permuted view: original [4, 5, 6] permuted to [6, 4, 5] with strides [1, 30, 6]
        var data3d = new float[4 * 5 * 6];
        for (int i = 0; i < data3d.Length; i++) data3d[i] = i + 1f;
        var view3d = new TensorView<float>(data3d, new[] { 6, 4, 5 }, new[] { 1, 30, 6 }, 0, 120);
        var dst3d = new float[120];
        view3d.CopyTo(dst3d);
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 5; k++)
                {
                    int flat = (i * 4 + j) * 5 + k;
                    float expected = data3d[j * 30 + k * 6 + i];
                    Assert.Equal(expected, view3d.GetFlat(flat));
                    Assert.Equal(expected, dst3d[flat]);
                }
    }
#endif

    [Fact]
    public void SafetensorsMmapReader_ReadsTypedAndRawPayloads()
    {
        using var scope = PersistenceGuard.InternalOperation();
        string path = Path.Combine(Path.GetTempPath(), $"wave52_mmap_{Guid.NewGuid():N}.safetensors");
        try
        {
            var data = new float[16384];
            for (int i = 0; i < data.Length; i++) data[i] = MathF.Sin(i * 0.01f);
            var t = new Tensor<float>(data, new[] { 128, 128 });
            using (var w = SafetensorsWriter.Create(path))
            {
                w.Metadata["source"] = "wave52";
                w.Add("w", t);
                w.Save();
            }

            using var mmap = SafetensorsMmapReader.Open(path);
            Assert.Equal("wave52", mmap.Metadata["source"]);
            var loaded = mmap.ReadTensor<float>("w");
            Assert.Equal(new[] { 128, 128 }, loaded._shape);
            Assert.Equal(data, loaded.ToArray());

            var raw = mmap.ReadRawBytes("w");
            Assert.Equal(data.Length * 4, raw.Length);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void ShardedSafetensors_WriteAndRead_MultiShardAndDuplicateReject()
    {
        using var scope = PersistenceGuard.InternalOperation();
        string dir = Path.Combine(Path.GetTempPath(), $"wave52_shard_{Guid.NewGuid():N}");
        try
        {
            var writer = new ShardedSafetensorsWriter(dir, "model", shardSizeBytes: 2048);
            writer.Metadata["arch"] = "test";
            var tensors = new float[8][];
            for (int i = 0; i < 8; i++)
            {
                tensors[i] = new float[256];
                for (int j = 0; j < 256; j++) tensors[i][j] = i * 100f + j;
                writer.Add($"layer.{i}.weight", new Tensor<float>(tensors[i], new[] { 16, 16 }));
            }
            Assert.Throws<ArgumentException>(() =>
                writer.Add("layer.0.weight", new Tensor<float>(tensors[0], new[] { 16, 16 })));

            int shardCount = writer.Save();
            Assert.True(shardCount >= 4);

            string indexPath = Path.Combine(dir, "model.safetensors.index.json");
            using var reader = ShardedSafetensorsReader.Open(indexPath);
            Assert.Equal("test", reader.Metadata["arch"]);
            for (int i = 0; i < 8; i++)
                Assert.Equal(tensors[i], reader.ReadTensor<float>($"layer.{i}.weight").ToArray());
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }
}
