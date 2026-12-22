using System;
using System.IO;
using System.Text;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.Licensing;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Serialization.Safetensors;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave50Tests
{
    [Fact]
    public void Safetensors_RoundTrip_MultipleTypes_AndDuplicateDetection()
    {
        using var scope = PersistenceGuard.InternalOperation();
        using var ms = new MemoryStream();

        var f32Data = new float[16384];
        for (int i = 0; i < f32Data.Length; i++)
            f32Data[i] = (i - 8192) * 0.0125f;
        var f32Tensor = new Tensor<float>(f32Data, new[] { 128, 128 });

        var i64Data = new long[512];
        for (int i = 0; i < i64Data.Length; i++)
            i64Data[i] = (long)i * 1000003L - 500000L;
        var i64Tensor = new Tensor<long>(i64Data, new[] { 16, 32 });

        var rawBytes = new byte[64];
        for (int i = 0; i < rawBytes.Length; i++) rawBytes[i] = (byte)(i * 3 + 7);

        using (var writer = SafetensorsWriter.ToStream(ms))
        {
            writer.Metadata["format"] = "pt";
            writer.Add("layer0.weight", f32Tensor);
            writer.Add("layer0.ids", i64Tensor);
            writer.AddRaw("layer0.fp8", SafetensorsDtype.F8_E4M3, new long[] { 8, 8 }, rawBytes);

            Assert.Throws<ArgumentException>(() => writer.Add("layer0.weight", f32Tensor));
            Assert.Throws<ArgumentException>(() => writer.AddRaw("layer0.fp8", SafetensorsDtype.F8_E4M3, new long[] { 8, 8 }, rawBytes));
            writer.Save();
        }

        // Verify 8-byte header alignment
        ms.Position = 0;
        var headerLenBuf = new byte[8];
        Assert.Equal(8, ms.Read(headerLenBuf, 0, 8));
        ulong headerLen = BitConverter.ToUInt64(headerLenBuf, 0);
        Assert.Equal(0UL, headerLen % 8UL);

        ms.Position = 0;
        using var reader = SafetensorsReader.FromStream(ms);
        Assert.Equal("pt", reader.Metadata["format"]);

        var loadedF32 = reader.ReadTensor<float>("layer0.weight");
        Assert.Equal(new[] { 128, 128 }, loadedF32._shape);
        var loadedF32Arr = loadedF32.ToArray();
        for (int i = 0; i < f32Data.Length; i++)
            Assert.Equal(f32Data[i], loadedF32Arr[i]);

        var loadedI64 = reader.ReadTensor<long>("layer0.ids");
        Assert.Equal(new[] { 16, 32 }, loadedI64._shape);
        var loadedI64Arr = loadedI64.ToArray();
        for (int i = 0; i < i64Data.Length; i++)
            Assert.Equal(i64Data[i], loadedI64Arr[i]);

        var loadedRaw = reader.ReadRawBytes("layer0.fp8");
        Assert.Equal(rawBytes, loadedRaw);
    }

    [Fact]
    public void SafetensorsReader_TruncatedPayload_ThrowsEndOfStream()
    {
        using var scope = PersistenceGuard.InternalOperation();
        using var ms = new MemoryStream();
        var t = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 4 });
        using (var writer = SafetensorsWriter.ToStream(ms))
        {
            writer.Add("w", t);
            writer.Save();
        }

        // Truncate last 4 bytes of payload
        ms.SetLength(ms.Length - 4);
        ms.Position = 0;
        using var reader = SafetensorsReader.FromStream(ms);
        Assert.Throws<EndOfStreamException>(() => reader.ReadTensor<float>("w"));
    }

    [Fact]
    public void TensorTable_WriteAndRead_RoundTrip_FloatDoubleInt()
    {
        // Float
        {
            var wArr = new float[8192];
            for (int i = 0; i < wArr.Length; i++) wArr[i] = MathF.Sin(i * 0.01f);
            var w = new Tensor<float>(wArr, new[] { 64, 128 });
            var inp = new Tensor<float>(new[] { 64, 128 });
            var outBuf = new Tensor<float>(new[] { 64, 128 });
            var step = new CompiledStep<float>("Add", (eng, dst) => { }, outBuf, new[] { inp, w }, null, null);
            var steps = new[] { step };
            var map = TensorTableWriter.BuildMap(steps, inp, new[] { w });

            using var ms = new MemoryStream();
            using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
                TensorTableWriter.Write(bw, map, steps, inp, new[] { w });

            ms.Position = 0;
            using var br = new BinaryReader(ms, Encoding.UTF8, leaveOpen: true);
            var loaded = TensorTableReader.Read<float>(br);
            Assert.Equal(map.Count, loaded.Length);
            int wId = map.GetId(w);
            Assert.Equal(wArr, loaded[wId].ToArray());
        }

        // Double
        {
            var wArr = new double[4096];
            for (int i = 0; i < wArr.Length; i++) wArr[i] = Math.Cos(i * 0.02);
            var w = new Tensor<double>(wArr, new[] { 64, 64 });
            var inp = new Tensor<double>(new[] { 64, 64 });
            var outBuf = new Tensor<double>(new[] { 64, 64 });
            var step = new CompiledStep<double>("Add", (eng, dst) => { }, outBuf, new[] { inp, w }, null, null);
            var steps = new[] { step };
            var map = TensorTableWriter.BuildMap(steps, inp, new[] { w });

            using var ms = new MemoryStream();
            using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
                TensorTableWriter.Write(bw, map, steps, inp, new[] { w });

            ms.Position = 0;
            using var br = new BinaryReader(ms, Encoding.UTF8, leaveOpen: true);
            var loaded = TensorTableReader.Read<double>(br);
            int wId = map.GetId(w);
            Assert.Equal(wArr, loaded[wId].ToArray());
        }

        // Int
        {
            var wArr = new int[2048];
            for (int i = 0; i < wArr.Length; i++) wArr[i] = i * 17 - 10000;
            var w = new Tensor<int>(wArr, new[] { 32, 64 });
            var inp = new Tensor<int>(new[] { 32, 64 });
            var outBuf = new Tensor<int>(new[] { 32, 64 });
            var step = new CompiledStep<int>("Add", (eng, dst) => { }, outBuf, new[] { inp, w }, null, null);
            var steps = new[] { step };
            var map = TensorTableWriter.BuildMap(steps, inp, new[] { w });

            using var ms = new MemoryStream();
            using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
                TensorTableWriter.Write(bw, map, steps, inp, new[] { w });

            ms.Position = 0;
            using var br = new BinaryReader(ms, Encoding.UTF8, leaveOpen: true);
            var loaded = TensorTableReader.Read<int>(br);
            int wId = map.GetId(w);
            Assert.Equal(wArr, loaded[wId].ToArray());
        }
    }

    [Fact]
    public void SavedStateSerializer_RoundTrip_BulkArrays_Strings_Tensors()
    {
        var intArr = new int[4096];
        var longArr = new long[2048];
        var boolArr = new bool[3000];
        var slopeArr = new float[1024];
        for (int i = 0; i < intArr.Length; i++) intArr[i] = i * 31 - 50000;
        for (int i = 0; i < longArr.Length; i++) longArr[i] = (long)i * 999983L - 123456789L;
        for (int i = 0; i < boolArr.Length; i++) boolArr[i] = (i % 3) == 0;
        for (int i = 0; i < slopeArr.Length; i++) slopeArr[i] = 0.01f * (i + 1);

        var maskTensor = new Tensor<bool>(boolArr, new[] { 3000 });
        var idxTensor = new Tensor<int>(intArr, new[] { 64, 64 });
        var fusedParams = new FusedActivationParams
        {
            Alpha = 0.25f,
            Beta = null,
            Theta = 1.5f,
            PReluSlope = slopeArr
        };

        var tRef = new Tensor<float>(new[] { 4 });
        var map = new TensorIdMap<float>();
        map.GetOrAdd(tRef);

        var state = new object[]
        {
            42,
            intArr,
            longArr,
            boolArr,
            "hello-wave50-serialization",
            fusedParams,
            maskTensor,
            idxTensor,
            tRef
        };

        using var ms = new MemoryStream();
        using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
            SavedStateSerializer.Write(bw, state, map);

        ms.Position = 0;
        using var br = new BinaryReader(ms, Encoding.UTF8, leaveOpen: true);
        var loaded = SavedStateSerializer.Read(br, new[] { tRef });
        Assert.NotNull(loaded);
        Assert.Equal(state.Length, loaded.Length);
        Assert.Equal(42, (int)loaded[0]);
        Assert.Equal(intArr, (int[])loaded[1]);
        Assert.Equal(longArr, (long[])loaded[2]);
        Assert.Equal(boolArr, (bool[])loaded[3]);
        Assert.Equal("hello-wave50-serialization", (string)loaded[4]);

        var loadedParams = Assert.IsType<FusedActivationParams>(loaded[5]);
        Assert.Equal(0.25f, loadedParams.Alpha);
        Assert.Null(loadedParams.Beta);
        Assert.Equal(1.5f, loadedParams.Theta);
        Assert.Equal(slopeArr, loadedParams.PReluSlope);

        Assert.Equal(boolArr, (bool[])loaded[6]);
        var loadedIdx = Assert.IsType<Tensor<int>>(loaded[7]);
        Assert.Equal(new[] { 64, 64 }, loadedIdx._shape);
        Assert.Equal(intArr, loadedIdx.ToArray());
        Assert.Same(tRef, loaded[8]);
    }

    [Fact]
    public void XXHash64_MatchesReferenceAcrossLengthsAndSeeds()
    {
        // Empty buffer parity against reference implementation
        Assert.Equal(ReferenceXXHash64(Array.Empty<byte>(), 0, 0, 0UL), XXHash64.Compute(Array.Empty<byte>(), 0, 0, 0UL));
        Assert.Equal(ReferenceXXHash64(Array.Empty<byte>(), 0, 0, 2654435761UL), XXHash64.Compute(Array.Empty<byte>(), 0, 0, 2654435761UL));

        var data = new byte[4096];
        var rng = new Random(50);
        rng.NextBytes(data);

        int[] lengths = { 0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 255, 1024, 4096 };
        ulong[] seeds = { 0UL, 1UL, 0x9E3779B185EBCA87UL };

        foreach (int len in lengths)
        {
            foreach (ulong seed in seeds)
            {
                ulong actual = XXHash64.Compute(data, 0, len, seed);
                ulong expected = ReferenceXXHash64(data, 0, len, seed);
                Assert.Equal(expected, actual);
            }
        }

        // Non-zero offset test
        Assert.Equal(
            ReferenceXXHash64(data, 13, 517, 12345UL),
            XXHash64.Compute(data, 13, 517, 12345UL));
    }

    private static ulong ReferenceXXHash64(byte[] data, int offset, int length, ulong seed)
    {
        const ulong P1 = 0x9E3779B185EBCA87UL;
        const ulong P2 = 0x14DEF9DEA2F79CD6UL;
        const ulong P3 = 0x0000000165EBCA87UL;
        const ulong P4 = 0x9E3779B185EBCA87UL;
        const ulong P5 = 0x27D4EB2F165B7D76UL;

        static ulong Rotl(ulong v, int c) => (v << c) | (v >> (64 - c));
        static ulong Round(ulong acc, ulong inp) => Rotl(acc + inp * P2, 31) * P1;
        static ulong Merge(ulong acc, ulong val) => (acc ^ Round(0, val)) * P1 + P4;

        ulong h;
        int rem = length;
        int idx = offset;
        if (length >= 32)
        {
            ulong v1 = seed + P1 + P2;
            ulong v2 = seed + P2;
            ulong v3 = seed;
            ulong v4 = seed - P1;
            do
            {
                v1 = Round(v1, BitConverter.ToUInt64(data, idx)); idx += 8;
                v2 = Round(v2, BitConverter.ToUInt64(data, idx)); idx += 8;
                v3 = Round(v3, BitConverter.ToUInt64(data, idx)); idx += 8;
                v4 = Round(v4, BitConverter.ToUInt64(data, idx)); idx += 8;
                rem -= 32;
            } while (rem >= 32);
            h = Rotl(v1, 1) + Rotl(v2, 7) + Rotl(v3, 12) + Rotl(v4, 18);
            h = Merge(h, v1);
            h = Merge(h, v2);
            h = Merge(h, v3);
            h = Merge(h, v4);
        }
        else
        {
            h = seed + P5;
        }
        h += (ulong)length;
        while (rem >= 8)
        {
            h ^= Round(0, BitConverter.ToUInt64(data, idx));
            h = Rotl(h, 27) * P1 + P4;
            idx += 8; rem -= 8;
        }
        while (rem >= 4)
        {
            h ^= BitConverter.ToUInt32(data, idx) * P1;
            h = Rotl(h, 23) * P2 + P3;
            idx += 4; rem -= 4;
        }
        while (rem > 0)
        {
            h ^= data[idx] * P5;
            h = Rotl(h, 11) * P1;
            idx++; rem--;
        }
        h ^= h >> 33; h *= P2;
        h ^= h >> 29; h *= P3;
        h ^= h >> 32;
        return h;
    }
}
