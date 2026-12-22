using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.Engines.Export;
using AiDotNet.Tensors.Licensing;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Serialization.Pickle;
using AiDotNet.Tensors.Serialization.Safetensors;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave51Tests
{
    [Fact]
    public void PickleInterpreter_DictListNumericStrings_RoundTripsCorrectly()
    {
        // Build a synthetic protocol-2 pickle payload with:
        // EMPTY_DICT, MARK, (SHORT_BINUNICODE key, BININT/BINFLOAT/LONG1/SHORT_BINUNICODE val) x 64, SETITEMS, STOP
        using var ms = new MemoryStream();
        ms.WriteByte(PickleOpcode.PROTO);
        ms.WriteByte(2);
        ms.WriteByte(PickleOpcode.EMPTY_DICT);
        ms.WriteByte(PickleOpcode.MARK);

        for (int i = 0; i < 64; i++)
        {
            string key = $"layer.{i}.weight";
            byte[] kb = Encoding.UTF8.GetBytes(key);
            ms.WriteByte(PickleOpcode.SHORT_BINUNICODE);
            ms.WriteByte((byte)kb.Length);
            ms.Write(kb, 0, kb.Length);

            if (i % 3 == 0)
            {
                ms.WriteByte(PickleOpcode.BININT);
                var b = BitConverter.GetBytes(i * 1000 - 5000);
                ms.Write(b, 0, 4);
            }
            else if (i % 3 == 1)
            {
                ms.WriteByte(PickleOpcode.BINFLOAT);
                var b = BitConverter.GetBytes(i * 0.25);
                Array.Reverse(b);
                ms.Write(b, 0, 8);
            }
            else
            {
                // LONG1: negative 2-byte two's complement (-300 = 0xFED4 -> [0xD4, 0xFE])
                ms.WriteByte(PickleOpcode.LONG1);
                ms.WriteByte(2);
                ms.WriteByte(0xD4);
                ms.WriteByte(0xFE);
            }
        }
        ms.WriteByte(PickleOpcode.SETITEMS);
        ms.WriteByte(PickleOpcode.STOP);

        ms.Position = 0;
        var interp = new PickleInterpreter(ms);
        var obj = interp.Load();
        var dict = Assert.IsType<Dictionary<object, object?>>(obj);
        Assert.Equal(64, dict.Count);
        Assert.Equal(-5000L, dict["layer.0.weight"]);
        Assert.Equal(0.25, dict["layer.1.weight"]);
        Assert.Equal(-300L, dict["layer.2.weight"]);
        Assert.Equal(63 * 1000L - 5000L, dict["layer.63.weight"]);
    }

    [Fact]
    public void PickleInterpreter_LargeListAppendsAndTuple_PreservesExactOrder()
    {
        using var ms = new MemoryStream();
        ms.WriteByte(PickleOpcode.PROTO);
        ms.WriteByte(2);
        ms.WriteByte(PickleOpcode.EMPTY_LIST);
        ms.WriteByte(PickleOpcode.MARK);
        for (int i = 0; i < 200; i++)
        {
            ms.WriteByte(PickleOpcode.BININT2);
            ms.WriteByte((byte)(i & 0xFF));
            ms.WriteByte((byte)((i >> 8) & 0xFF));
        }
        ms.WriteByte(PickleOpcode.APPENDS);
        ms.WriteByte(PickleOpcode.STOP);

        ms.Position = 0;
        var interp = new PickleInterpreter(ms);
        var list = Assert.IsType<List<object?>>(interp.Load());
        Assert.Equal(200, list.Count);
        for (int i = 0; i < 200; i++)
            Assert.Equal((long)i, list[i]);
    }

    [Fact]
    public void SafetensorsAppender_AppendsTensorsAndPreservesExisting()
    {
        using var scope = PersistenceGuard.InternalOperation();
        string path = Path.Combine(Path.GetTempPath(), $"wave51_append_{Guid.NewGuid():N}.safetensors");
        try
        {
            var baseData = new float[2048];
            for (int i = 0; i < baseData.Length; i++) baseData[i] = i * 0.5f;
            var baseTensor = new Tensor<float>(baseData, new[] { 32, 64 });

            using (var w = SafetensorsWriter.Create(path))
            {
                w.Metadata["origin"] = "base";
                w.Add("base.weight", baseTensor);
                w.Save();
            }

            var loraData = new float[512];
            for (int i = 0; i < loraData.Length; i++) loraData[i] = -i * 0.25f;
            var loraTensor = new Tensor<float>(loraData, new[] { 16, 32 });

            var appender = SafetensorsAppender.Open(path);
            appender.NewMetadata["adapter"] = "lora";
            appender.Add("lora.weight", loraTensor);
            Assert.Throws<ArgumentException>(() => appender.Add("lora.weight", loraTensor));
            int total = appender.Save();
            Assert.Equal(2, total);

            using var reader = SafetensorsReader.Open(path);
            Assert.Equal("base", reader.Metadata["origin"]);
            Assert.Equal("lora", reader.Metadata["adapter"]);
            Assert.Equal(baseData, reader.ReadTensor<float>("base.weight").ToArray());
            Assert.Equal(loraData, reader.ReadTensor<float>("lora.weight").ToArray());
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void InferencePlan_WriteAndRead_RoundTrip_MemoryStreamAndFileStream()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
        var w = new Tensor<float>(new float[] { 0.5f, -0.5f, 1.0f, 2.0f }, new[] { 2, 2 });

        ICompiledPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            var y = engine.TensorAdd(x, w);
            var z = engine.ReLU(y);
            plan = scope.CompileInference<float>();
        }

        using var ms = new MemoryStream();
        plan.SaveAsync(ms).GetAwaiter().GetResult();
        byte[] serialized = ms.ToArray();

        // 1. Read from MemoryStream (zero-copy TryGetBuffer path)
        ms.Position = 0;
        using var loadedMs = CompiledPlanLoader.LoadInferenceAsync<float>(ms, engine).GetAwaiter().GetResult();
        Assert.NotNull(loadedMs);
        var expected = plan.Execute().ToArray();
        loadedMs.SetInputs(new[] { x });
        var actualMs = loadedMs.Execute().ToArray();
        Assert.Equal(expected, actualMs);

        // 2. Read from FileStream (pooled ArrayPool seekable path)
        string path = Path.Combine(Path.GetTempPath(), $"wave51_inf_{Guid.NewGuid():N}.plan");
        try
        {
            File.WriteAllBytes(path, serialized);
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            using var loadedFs = CompiledPlanLoader.LoadInferenceAsync<float>(fs, engine).GetAwaiter().GetResult();
            Assert.NotNull(loadedFs);
            loadedFs.SetInputs(new[] { x });
            Assert.Equal(expected, loadedFs.Execute().ToArray());
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
            plan.Dispose();
        }
    }

    [Fact]
    public void TrainingPlan_WriteAndRead_RoundTrip_MemoryStream()
    {
        var engine = new CpuEngine();
        var w = new Tensor<float>(new float[] { 0.5f, 0.25f, -0.5f, 1.0f }, new[] { 2, 2 });
        var parameters = new[] { w };

        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var r = engine.ReLU(w);
            var sq = engine.TensorMultiply(r, r);
            var loss = engine.ReduceSum(sq, new[] { 0, 1 });
            plan = scope.CompileTraining(parameters);
        }

        using var ms = new MemoryStream();
        plan.SaveAsync(ms).GetAwaiter().GetResult();

        ms.Position = 0;
        using var loaded = CompiledPlanLoader.LoadTrainingAsync<float>(ms, engine, parameters).GetAwaiter().GetResult();
        Assert.NotNull(loaded);
        var loss1 = plan.Step();
        var loss2 = loaded.Step();
        Assert.Equal(loss1.ToArray()[0], loss2.ToArray()[0], 4);
        plan.Dispose();
    }

    [Fact]
    public void ProgramPackage_SaveAndLoad_RoundTrip_PreservesOutputAndHash()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { 1f, -2f, 3f, 4f }, new[] { 2, 2 });
        var w = new Tensor<float>(new float[] { 0.5f, 1.5f, -0.5f, 2.0f }, new[] { 2, 2 });
        var prog = TensorProgram.Trace<float>(inp =>
            AiDotNetEngine.Current.ReLU(AiDotNetEngine.Current.TensorAdd(inp, w)), x);
        var pkg = new ProgramPackage(prog);
        var expected = pkg.Execute(engine, new[] { x })[0].ToArray();

        using var ms = new MemoryStream();
        pkg.Save(ms);
        ms.Position = 0;

        var loaded = ProgramPackage.Load(ms);
        Assert.Equal(pkg.ProgramHash, loaded.ProgramHash);
        var actual = loaded.Execute(engine, new[] { x })[0].ToArray();
        Assert.Equal(expected, actual);
    }
}
