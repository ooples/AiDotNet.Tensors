using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave64Tests
{
    [Fact]
    public void VectorBase_CtorAndToString_MatchExpectedFormattingAndIsolation()
    {
        var previousCulture = Thread.CurrentThread.CurrentCulture;
        Thread.CurrentThread.CurrentCulture = CultureInfo.InvariantCulture;
        try
        {
            var src = new double[] { 1.0, 2.5, -3.0 };
            var v = new Vector<double>((IEnumerable<double>)src);
            src[0] = 999.0; // verify copy isolation
            Assert.Equal(1.0, v[0]);
            Assert.Equal("[1, 2.5, -3]", v.ToString());

            var fromList = new Vector<int>((IEnumerable<int>)new List<int> { 4, 5, 6 });
            Assert.Equal("[4, 5, 6]", fromList.ToString());

            var empty = new Vector<int>(0);
            Assert.Equal("[]", empty.ToString());
        }
        finally
        {
            Thread.CurrentThread.CurrentCulture = previousCulture;
        }
    }

    [Fact]
    public void MatrixBase_JaggedCtorAndSubMatrix_MatchExpectedValuesAndValidation()
    {
        double[][] rows =
        {
            new[] { 1.0, 2.0, 3.0 },
            new[] { 4.0, 5.0, 6.0 },
            new[] { 7.0, 8.0, 9.0 }
        };
        var m = new Matrix<double>((IEnumerable<IEnumerable<double>>)rows);
        rows[0][0] = -99.0; // verify copy isolation
        Assert.Equal(1.0, m[0, 0]);
        Assert.Equal(9.0, m[2, 2]);

        var sub = m.SubMatrix(0, 2, new List<int> { 0, 2 });
        Assert.Equal(2, sub.Rows);
        Assert.Equal(2, sub.Columns);
        Assert.Equal(1.0, sub[0, 0]);
        Assert.Equal(3.0, sub[0, 1]);
        Assert.Equal(4.0, sub[1, 0]);
        Assert.Equal(6.0, sub[1, 1]);

        Assert.Throws<ArgumentException>(() => m.SubMatrix(0, 2, new List<int> { 0, 9 }));
    }

    [Fact]
    public void DirectPtxProfilerEvidence_FromNcuCsv_ParsesColumnOrientedSpillMetrics()
    {
        string tempFile = Path.Combine(Path.GetTempPath(), "aidotnet_wave64_" + Guid.NewGuid().ToString("N") + ".csv");
        try
        {
            File.WriteAllText(tempFile,
                "ID,sass__inst_executed_register_spilling.sum,sass__inst_executed_local_loads.sum,sass__inst_executed_local_stores.sum,l1tex__t_requests_pipe_lsu_mem_local_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_local_op_st.sum\n" +
                "0,0,0,0,0,0\n" +
                "1,0,0,0,0,0\n");

            var ev = DirectPtxProfilerEvidence.FromNcuCsv(tempFile);
            Assert.True(ev.ProvesZeroExecutedSpills);
            Assert.Equal(5, ev.ObservedMetricGroups);
            Assert.Equal(0, ev.RegisterSpillInstructions);
        }
        finally
        {
            try { if (File.Exists(tempFile)) File.Delete(tempFile); } catch { }
        }
    }
}
