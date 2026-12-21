using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Einsum;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Serialization.Pickle;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave48Tests
{
    [Fact]
    public void EinsumEquation_Parse_ExplicitImplicitWhitespaceAndErrors()
    {
        var eq1 = EinsumEquation.Parse("ij,jk->ik");
        var eq1Cached = EinsumEquation.Parse("ij,jk->ik");
        Assert.Same(eq1, eq1Cached);
        Assert.Equal(2, eq1.Operands.Count);
        Assert.Equal(new[] { 'i', 'k' }, eq1.Output.Labels);
        Assert.Contains('j', eq1.ContractionLabels);

        var eqWs = EinsumEquation.Parse("  ...ij , ...jk -> ...ik  ");
        Assert.True(eqWs.HasEllipsis);
        Assert.True(eqWs.Output.HasEllipsis);
        Assert.Equal(new[] { 'i', 'k' }, eqWs.Output.Labels);

        var eqImpl = EinsumEquation.Parse("ij,jk");
        Assert.False(eqImpl.HasExplicitOutput);
        Assert.Equal(new[] { 'i', 'k' }, eqImpl.Output.Labels);

        Assert.Throws<EinsumSyntaxException>(() => EinsumEquation.Parse("ij,jk->ikk"));
        Assert.Throws<EinsumSyntaxException>(() => EinsumEquation.Parse("ij,jk->iz"));
        Assert.Throws<EinsumSyntaxException>(() => EinsumEquation.Parse("ij->ik->jk"));
    }

    [Fact]
    public void LayerStatisticsCapture_BeginStepResample_DistinctInRange()
    {
        var engine = new CpuEngine();
        var w = new Tensor<float>(new[] { 8, 4 });
        var x = new Tensor<float>(new[] { 32, 8 });
        var rng = new Random(4801);
        var wArr = w.GetDataArray();
        var xArr = x.GetDataArray();
        for (int i = 0; i < wArr.Length; i++) wArr[i] = (float)(rng.NextDouble() - 0.5);
        for (int i = 0; i < xArr.Length; i++) xArr[i] = (float)(rng.NextDouble() - 0.5);

        using var capture = new LayerStatisticsCapture<float>(sampledRows: 12, seed: 48);
        capture.Watch(w);
        for (int step = 0; step < 5; step++)
        {
            capture.BeginStep();
            using (var tape = new GradientTape<float>())
            {
                var y = engine.TensorMatMul(x, w);
                var loss = engine.ReduceSum(y, null, false);
                tape.ComputeGradients(loss, new[] { w });
            }
            Assert.True(capture.Statistics.TryGetValue(w, out var st));
            Assert.NotNull(st);
            Assert.Equal(32, st.TotalRows);
            Assert.Equal(12, st.SampledRows);
            Assert.NotNull(st.InputRows);
            Assert.Equal(12, st.InputRows.Shape[0]);
            capture.EndStep();
        }
    }

    [Fact]
    public void TensorLifetimeAnalyzer_AndMemoryPlanner_ReuseAndInPlace()
    {
        var planner = new MemoryPlanner();
        int inp = planner.AddExternalInput(new[] { 4, 64 });
        int prev = inp;
        for (int i = 0; i < 20; i++)
        {
            int lin = planner.AddOp($"lin{i}", new[] { prev }, new[] { 4, 64 });
            prev = planner.AddOp($"relu{i}", new[] { lin }, new[] { 4, 64 }, canInPlace: true);
        }
        planner.MarkOutput(prev);

        var plan = planner.Plan();
        Assert.True(plan.SlotCount <= 3, $"Expected <= 3 reused slots, got {plan.SlotCount}");
        Assert.True(plan.SavingsRatio > 0.85);
        Assert.True(plan.InPlaceOpCount >= 18);
        Assert.Equal(-1, plan.GetSlotForTensor(inp));
    }

    [Fact]
    public void MemoryPlanningPass_ReusesDeadIntermediateStorage()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new[] { 4, 32 });
        var w = new Tensor<float>(new[] { 32, 32 });
        var steps = new List<CompiledStep<float>>();
        var prev = x;
        for (int i = 0; i < 8; i++)
        {
            var next = new Tensor<float>(new[] { 4, 32 });
            var a = prev;
            var b = w;
            steps.Add(new CompiledStep<float>(
                "MatMul",
                (eng, dst) => { },
                next,
                new[] { a, b },
                null,
                null));
            prev = next;
        }
        var pass = new MemoryPlanningPass();
        var optimized = pass.TryOptimize(steps.ToArray(), engine, prev);
        Assert.NotNull(optimized);
        // Distinct backing storage objects should be strictly fewer than the 8 produced intermediates
        var storages = new HashSet<object>();
        for (int i = 0; i < optimized.Length; i++)
            storages.Add(optimized[i].OutputBuffer._storage);
        Assert.True(storages.Count < 8, $"Expected storage reuse (< 8 distinct storages), got {storages.Count}");
    }

    [Fact]
    public void PtReader_ZipArchiveDirectRead_LoadsMultipleTensors()
    {
        // Build a minimal valid zip-format .pt archive containing 16 float32 tensors
        using var zipStream = new MemoryStream();
        using (var zip = new ZipArchive(zipStream, ZipArchiveMode.Create, leaveOpen: true))
        {
            int numTensors = 16;
            int elems = 64;
            for (int t = 0; t < numTensors; t++)
            {
                var entry = zip.CreateEntry($"archive/data/{t}", CompressionLevel.NoCompression);
                using var es = entry.Open();
                var bytes = new byte[elems * sizeof(float)];
                for (int i = 0; i < elems; i++)
                    BitConverter.GetBytes((float)(t * 100 + i)).CopyTo(bytes, i * 4);
                es.Write(bytes, 0, bytes.Length);
            }
            // Write a simple pickle-v2 dict of 16 tensors via torch._utils._rebuild_tensor_v2
            var pkl = BuildMinimalPtPickle(numTensors, elems);
            var pklEntry = zip.CreateEntry("archive/data.pkl", CompressionLevel.NoCompression);
            using var pes = pklEntry.Open();
            pes.Write(pkl, 0, pkl.Length);
        }
        zipStream.Position = 0;
        var reader = PtReader.FromStream(zipStream);
        Assert.Equal(16, reader.Tensors.Count);
        var t5 = PtReader.ToTensor<float>(reader.Tensors["w5"]);
        Assert.Equal(64, t5.Length);
        Assert.Equal(500f, t5[0]);
        Assert.Equal(563f, t5[63]);
    }

    private static byte[] BuildMinimalPtPickle(int numTensors, int elems)
    {
        // Minimal pickle protocol 2 stream creating a dict {"w0": _rebuild_tensor_v2(BINPERSID(...), ...), ...}
        using var ms = new MemoryStream();
        ms.WriteByte(0x80); ms.WriteByte(2); // PROTO 2
        ms.WriteByte((byte)'}'); // EMPTY_DICT
        ms.WriteByte((byte)'('); // MARK
        for (int t = 0; t < numTensors; t++)
        {
            WriteShortBinUnicode(ms, $"w{t}");
            // Global torch._utils _rebuild_tensor_v2
            WriteGlobal(ms, "torch._utils", "_rebuild_tensor_v2");
            ms.WriteByte((byte)'('); // MARK for args tuple
            // BINPERSID: ('storage', FloatStorage, key, 'cpu', elems)
            ms.WriteByte((byte)'(');
            WriteShortBinUnicode(ms, "storage");
            WriteShortBinUnicode(ms, "FloatStorage");
            WriteShortBinUnicode(ms, t.ToString());
            WriteShortBinUnicode(ms, "cpu");
            WriteBinInt(ms, elems);
            ms.WriteByte((byte)'t'); // TUPLE
            ms.WriteByte((byte)'Q'); // BINPERSID
            // storage_offset = 0
            ms.WriteByte((byte)'K'); ms.WriteByte(0);
            // size = (elems,)
            WriteBinInt(ms, elems);
            ms.WriteByte(0x85); // TUPLE1
            // stride = (1,)
            ms.WriteByte((byte)'K'); ms.WriteByte(1);
            ms.WriteByte(0x85); // TUPLE1
            // requires_grad = False
            ms.WriteByte(0x89); // NEWFALSE
            // backward_hooks = {}
            ms.WriteByte((byte)'}');
            ms.WriteByte((byte)'t'); // TUPLE
            ms.WriteByte((byte)'R'); // REDUCE
        }
        ms.WriteByte((byte)'u'); // SETITEMS
        ms.WriteByte((byte)'.'); // STOP
        return ms.ToArray();
    }

    private static void WriteShortBinUnicode(MemoryStream ms, string s)
    {
        var b = Encoding.UTF8.GetBytes(s);
        ms.WriteByte(0x8C); // SHORT_BINUNICODE
        ms.WriteByte((byte)b.Length);
        ms.Write(b, 0, b.Length);
    }

    private static void WriteGlobal(MemoryStream ms, string mod, string name)
    {
        ms.WriteByte((byte)'c');
        var b = Encoding.ASCII.GetBytes(mod + "\n" + name + "\n");
        ms.Write(b, 0, b.Length);
    }

    private static void WriteBinInt(MemoryStream ms, int val)
    {
        ms.WriteByte((byte)'J');
        var b = BitConverter.GetBytes(val);
        ms.Write(b, 0, 4);
    }
}
