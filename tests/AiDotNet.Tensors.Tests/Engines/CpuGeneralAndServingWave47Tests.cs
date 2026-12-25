using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Einsum;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Serialization.TensorBoard;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave47Tests
{
    [Fact]
    public void CpuFusedOperations_LayerNormResidualSoftmaxBiasDropoutSparseLinear_MatchScalar()
    {
        var rng = new Random(4701);
        int batch = 5;
        int feat = 71; // non-multiple of 8 to test SIMD + scalar tail
        var input = new float[batch * feat];
        var residual = new float[batch * feat];
        var gamma = new float[feat];
        var beta = new float[feat];
        var mask = new float[batch * feat];
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            residual[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            mask[i] = rng.NextDouble() > 0.3 ? 1f : 0f;
        }
        for (int i = 0; i < feat; i++)
        {
            gamma[i] = (float)(0.5 + rng.NextDouble());
            beta[i] = (float)(rng.NextDouble() - 0.5);
        }

        // 1. FusedLayerNormActivation (None, ReLU, GELU, Sigmoid)
        foreach (var act in new[] { FusedActivationType.None, FusedActivationType.ReLU, FusedActivationType.GELU, FusedActivationType.Sigmoid })
        {
            var actual = new float[batch * feat];
            CpuFusedOperations.FusedLayerNormActivation(input, gamma, beta, actual, batch, feat, 1e-5f, act);
            var actFn = act == FusedActivationType.None ? null : CpuFusedOperations.GetFloatActivation(act);
            for (int b = 0; b < batch; b++)
            {
                int off = b * feat;
                float mean = 0f;
                for (int i = 0; i < feat; i++) mean += input[off + i];
                mean /= feat;
                float varSum = 0f;
                for (int i = 0; i < feat; i++) { float d = input[off + i] - mean; varSum += d * d; }
                float invStd = 1f / MathF.Sqrt(varSum / feat + 1e-5f);
                for (int i = 0; i < feat; i++)
                {
                    float s = (input[off + i] - mean) * invStd * gamma[i] + beta[i];
                    float exp = actFn is not null ? actFn(s) : s;
                    Assert.True(MathF.Abs(actual[off + i] - exp) < 1e-3f, $"LN {act} mismatch at ({b},{i}): {actual[off + i]} vs {exp}");
                }
            }
        }

        // 2. FusedResidualLayerNorm
        var resOut = new float[batch * feat];
        CpuFusedOperations.FusedResidualLayerNorm(input, residual, gamma, beta, resOut, batch, feat, 1e-5f);
        for (int b = 0; b < batch; b++)
        {
            int off = b * feat;
            float mean = 0f;
            for (int i = 0; i < feat; i++) mean += input[off + i] + residual[off + i];
            mean /= feat;
            float varSum = 0f;
            for (int i = 0; i < feat; i++) { float d = (input[off + i] + residual[off + i]) - mean; varSum += d * d; }
            float invStd = 1f / MathF.Sqrt(varSum / feat + 1e-5f);
            for (int i = 0; i < feat; i++)
            {
                float exp = ((input[off + i] + residual[off + i]) - mean) * invStd * gamma[i] + beta[i];
                Assert.True(MathF.Abs(resOut[off + i] - exp) < 1e-4f);
            }
        }

        // 3. FusedScaledSoftmax
        var smOut = new float[batch * feat];
        float scale = 1f / MathF.Sqrt(feat);
        CpuFusedOperations.FusedScaledSoftmax(input, smOut, batch, feat, scale);
        for (int b = 0; b < batch; b++)
        {
            int off = b * feat;
            float maxV = float.NegativeInfinity;
            for (int i = 0; i < feat; i++) maxV = MathF.Max(maxV, input[off + i] * scale);
            float sum = 0f;
            var expected = new float[feat];
            for (int i = 0; i < feat; i++) { expected[i] = MathF.Exp(input[off + i] * scale - maxV); sum += expected[i]; }
            for (int i = 0; i < feat; i++)
                Assert.True(MathF.Abs(smOut[off + i] - expected[i] / sum) < 1e-4f);
        }

        // 4. FusedBiasDropout
        var bdOut = new float[batch * feat];
        CpuFusedOperations.FusedBiasDropout(input, beta, bdOut, mask, batch, feat, 1.25f);
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < feat; i++)
            {
                int idx = b * feat + i;
                float exp = (input[idx] + beta[i]) * mask[idx] * 1.25f;
                Assert.True(MathF.Abs(bdOut[idx] - exp) < 1e-5f);
            }

        // 5. FusedSparseLinear (ReLU & None)
        int inF = 16, outF = 12;
        var sIn = new Tensor<float>(new[] { 3, inF });
        var sInArr = sIn.GetDataArray();
        for (int i = 0; i < sInArr.Length; i++) sInArr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var rowPtrs = new int[outF + 1];
        var colsList = new List<int>();
        var valsList = new List<float>();
        for (int j = 0; j < outF; j++)
        {
            rowPtrs[j] = colsList.Count;
            for (int k = 0; k < inF; k += 3)
            {
                colsList.Add((k + j) % inF);
                valsList.Add((float)(rng.NextDouble() * 2.0 - 1.0));
            }
        }
        rowPtrs[outF] = colsList.Count;
        var sVals = new Tensor<float>(valsList.ToArray(), new[] { valsList.Count });
        var sBias = new Tensor<float>(new[] { outF });
        for (int j = 0; j < outF; j++) sBias[j] = (float)(rng.NextDouble() - 0.5);
        var sOut = new Tensor<float>(new[] { 3, outF });
        CpuFusedOperations.FusedSparseLinear(sIn, rowPtrs, colsList.ToArray(), sVals, sBias, FusedActivationType.ReLU, sOut);
        for (int b = 0; b < 3; b++)
            for (int j = 0; j < outF; j++)
            {
                float sum = sBias[j];
                for (int p = rowPtrs[j]; p < rowPtrs[j + 1]; p++)
                    sum += sIn[b, colsList[p]] * valsList[p];
                float exp = sum > 0f ? sum : 0f;
                Assert.True(MathF.Abs(sOut[b, j] - exp) < 1e-4f);
            }
    }

    [Fact]
    public unsafe void FusedOptimizer_RMSpropCentered_Rprop_FTRL_MatchScalar()
    {
        var rng = new Random(4702);
        int n = 75; // non-multiple of 8

        // RMSpropCentered
        float[] p1 = new float[n], p2 = new float[n], g = new float[n];
        float[] v1 = new float[n], v2 = new float[n], ga1 = new float[n], ga2 = new float[n];
        for (int i = 0; i < n; i++)
        {
            p1[i] = p2[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            g[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            ga1[i] = ga2[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
            // Keep realistic E[g^2] >= E[g]^2 except index 3 which explicitly tests variance < 0 clamp
            v1[i] = v2[i] = i == 3 ? 0.0001f : ga1[i] * ga1[i] + (float)(0.05 + rng.NextDouble() * 0.5);
        }
        fixed (float* pp = p1, pg = g, pv = v1, pga = ga1)
            FusedOptimizer.RMSpropCenteredUpdate(pp, pg, pv, pga, n, 0.01f, 0.9f, 1e-8f);
        for (int i = 0; i < n; i++)
        {
            v2[i] = 0.9f * v2[i] + (1f - 0.9f) * g[i] * g[i];
            ga2[i] = 0.9f * ga2[i] + (1f - 0.9f) * g[i];
            float variance = v2[i] - ga2[i] * ga2[i];
            if (variance < 0f) variance = 0f;
            p2[i] -= 0.01f * g[i] / (MathF.Sqrt(variance) + 1e-8f);
            float tol = 1e-5f * MathF.Max(1f, MathF.Abs(p2[i]));
            Assert.True(MathF.Abs(p1[i] - p2[i]) <= tol, $"p mismatch at {i}: {p1[i]} vs {p2[i]}");
            Assert.True(MathF.Abs(v1[i] - v2[i]) <= 1e-5f);
            Assert.True(MathF.Abs(ga1[i] - ga2[i]) <= 1e-5f);
        }

        // Rprop
        float[] rp1 = new float[n], rp2 = new float[n], rg = new float[n];
        float[] rpg1 = new float[n], rpg2 = new float[n], rs1 = new float[n], rs2 = new float[n];
        for (int i = 0; i < n; i++)
        {
            rp1[i] = rp2[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            rg[i] = i % 7 == 0 ? 0f : (float)(rng.NextDouble() * 2.0 - 1.0);
            rpg1[i] = rpg2[i] = i % 5 == 0 ? 0f : (float)(rng.NextDouble() * 2.0 - 1.0);
            rs1[i] = rs2[i] = (float)(0.01 + rng.NextDouble() * 0.5);
        }
        fixed (float* pp = rp1, pg = rg, ppg = rpg1, ps = rs1)
            FusedOptimizer.RpropUpdate(pp, pg, ppg, ps, n, 1.2f, 0.5f, 1e-6f, 50f);
        for (int i = 0; i < n; i++)
        {
            float prod = rpg2[i] * rg[i];
            if (prod > 0f) { rs2[i] = MathF.Min(rs2[i] * 1.2f, 50f); rp2[i] -= MathF.Sign(rg[i]) * rs2[i]; rpg2[i] = rg[i]; }
            else if (prod < 0f) { rs2[i] = MathF.Max(rs2[i] * 0.5f, 1e-6f); rpg2[i] = 0f; }
            else { rp2[i] -= MathF.Sign(rg[i]) * rs2[i]; rpg2[i] = rg[i]; }
            Assert.True(MathF.Abs(rp1[i] - rp2[i]) < 1e-5f);
            Assert.True(MathF.Abs(rs1[i] - rs2[i]) < 1e-5f);
            Assert.True(MathF.Abs(rpg1[i] - rpg2[i]) < 1e-5f);
        }

        // FTRL (both lrPower == -0.5f and lrPower == -0.25f)
        foreach (float lrPower in new[] { -0.5f, -0.25f })
        {
            float[] fp1 = new float[n], fp2 = new float[n], fg = new float[n];
            float[] fz1 = new float[n], fz2 = new float[n], fn1 = new float[n], fn2 = new float[n];
            for (int i = 0; i < n; i++)
            {
                fp1[i] = fp2[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                fg[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                fz1[i] = fz2[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
                fn1[i] = fn2[i] = (float)(0.1 + rng.NextDouble());
            }
            fixed (float* pp = fp1, pg = fg, pz = fz1, pn = fn1)
                FusedOptimizer.FTRLUpdateSimd(pp, pg, pz, pn, n, 0.1f, 0.05f, 0.01f, lrPower, 1.0f);
            for (int i = 0; i < n; i++)
            {
                float nOld = fn2[i];
                fn2[i] += fg[i] * fg[i];
                float sigma = (MathF.Pow(fn2[i], -lrPower) - MathF.Pow(nOld, -lrPower)) / 0.1f;
                fz2[i] += fg[i] - sigma * fp2[i];
                if (MathF.Abs(fz2[i]) <= 0.05f) fp2[i] = 0f;
                else
                {
                    float sgn = fz2[i] > 0f ? 1f : -1f;
                    fp2[i] = -(fz2[i] - sgn * 0.05f) / ((1.0f + MathF.Pow(fn2[i], -lrPower)) / 0.1f + 0.01f);
                }
                Assert.True(MathF.Abs(fp1[i] - fp2[i]) < 1e-4f);
                Assert.True(MathF.Abs(fz1[i] - fz2[i]) < 1e-4f);
                Assert.True(MathF.Abs(fn1[i] - fn2[i]) < 1e-5f);
            }
        }
    }

    [Fact]
    public void EinsumPathOptimizer_GreedyBitmask_ProducesValidOptimalChain()
    {
        var eq = EinsumEquation.Parse("ij,jk,kl,lm,mn->in");
        var binding = EinsumShapeBinding.Bind(eq, new[]
        {
            new[] { 10, 100 },
            new[] { 100, 5 },
            new[] { 5, 50 },
            new[] { 50, 4 },
            new[] { 4, 20 }
        });
        var path = EinsumPathOptimizer.Greedy(binding);
        Assert.Equal(4, path.Steps.Count);
        Assert.True(path.TotalFlops > 0);
        // Verify BuildPath accepts the greedy order and matches TotalFlops
        var rebuilt = EinsumPathOptimizer.BuildPath(binding, path.ContractionOrder, EinsumPathStrategy.Greedy);
        Assert.Equal(path.TotalFlops, rebuilt.TotalFlops);
    }

    [Fact]
    public void VectorAndMatrix_Wave47Ops_ParityAndRoundTrip()
    {
        var rng = new Random(4703);
        var vf = new Vector<float>(131);
        var vd = new Vector<double>(131);
        for (int i = 0; i < 131; i++)
        {
            double x = rng.NextDouble() * 10.0 - 5.0;
            vf[i] = (float)x;
            vd[i] = x;
        }

        // Variance parity
        float meanF = vf.Mean();
        float expectedVarF = 0f;
        for (int i = 0; i < vf.Length; i++) { float d = vf[i] - meanF; expectedVarF += d * d; }
        expectedVarF /= vf.Length;
        Assert.True(MathF.Abs(vf.Variance() - expectedVarF) < 1e-4f);

        double meanD = vd.Mean();
        double expectedVarD = 0.0;
        for (int i = 0; i < vd.Length; i++) { double d = vd[i] - meanD; expectedVarD += d * d; }
        expectedVarD /= vd.Length;
        Assert.True(Math.Abs(vd.Variance() - expectedVarD) < 1e-10);

        // Where / Select / OuterProduct / Serialize / Deserialize / Transpose / AppendAsMatrix
        var pos = vf.Where(x => x > 0f);
        Assert.True(pos.Length > 0 && pos.Length < vf.Length);
        for (int i = 0; i < pos.Length; i++) Assert.True(pos[i] > 0f);

        var doubled = vf.Select(x => x * 2f);
        for (int i = 0; i < vf.Length; i++) Assert.Equal(vf[i] * 2f, doubled[i]);

        var a = new Vector<float>(new float[] { 1f, 2f, 3f });
        var b = new Vector<float>(new float[] { 4f, 5f, 6f, 7f });
        var outer = a.OuterProduct(b);
        Assert.Equal(3, outer.Rows);
        Assert.Equal(4, outer.Columns);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++)
                Assert.Equal(a[i] * b[j], outer[i, j]);

        var vdRound = Vector<double>.Deserialize(vd.Serialize());
        Assert.Equal(vd.Length, vdRound.Length);
        for (int i = 0; i < vd.Length; i++) Assert.Equal(vd[i], vdRound[i]);

        var vfRound = Vector<float>.Deserialize(vf.Serialize());
        Assert.Equal(vf.Length, vfRound.Length);
        for (int i = 0; i < vf.Length; i++) Assert.Equal(vf[i], vfRound[i]);

        var tr = a.Transpose();
        Assert.Equal(3, tr.Rows);
        Assert.Equal(1, tr.Columns);
        Assert.Equal(2f, tr[1, 0]);

        var app = a.AppendAsMatrix(9f);
        Assert.Equal(1, app.Rows);
        Assert.Equal(4, app.Columns);
        Assert.Equal(9f, app[0, 3]);

        // Matrix Serialize/Deserialize, Slice, RemoveRow, RemoveColumn, GetRows
        var m = new Matrix<double>(17, 13);
        for (int i = 0; i < 17; i++)
            for (int j = 0; j < 13; j++)
                m[i, j] = i * 100.0 + j;

        var mRound = Matrix<double>.Deserialize(m.Serialize());
        Assert.Equal(17, mRound.Rows);
        Assert.Equal(13, mRound.Columns);
        for (int i = 0; i < 17; i++)
            for (int j = 0; j < 13; j++)
                Assert.Equal(m[i, j], mRound[i, j]);

        var sliced = m.Slice(3, 5);
        Assert.Equal(5, sliced.Rows);
        Assert.Equal(m[3, 7], sliced[0, 7]);
        Assert.Equal(m[7, 12], sliced[4, 12]);

        var remRow = m.RemoveRow(4);
        Assert.Equal(16, remRow.Rows);
        Assert.Equal(m[3, 2], remRow[3, 2]);
        Assert.Equal(m[5, 2], remRow[4, 2]);

        var remCol = m.RemoveColumn(5);
        Assert.Equal(12, remCol.Columns);
        Assert.Equal(m[2, 4], remCol[2, 4]);
        Assert.Equal(m[2, 6], remCol[2, 5]);

        var picked = m.GetRows(new[] { 10, 2, 16 });
        Assert.Equal(3, picked.Rows);
        Assert.Equal(m[10, 3], picked[0, 3]);
        Assert.Equal(m[2, 3], picked[1, 3]);
        Assert.Equal(m[16, 3], picked[2, 3]);
    }

    [Fact]
    public void TensorBoardSummaryWriter_Crc32CAndHistogram_Parity()
    {
        using var scope = AiDotNet.Tensors.Licensing.PersistenceGuard.InternalOperation();
        // Known CRC32C test vector: ASCII "123456789" -> 0xE3069283u
        byte[] vec = System.Text.Encoding.ASCII.GetBytes("123456789");
        Assert.Equal(0xE3069283u, TensorBoardSummaryWriter.Crc32C(vec));

        // Larger buffer parity against byte-by-byte Castagnoli reference
        var buf = new byte[1029];
        new Random(4704).NextBytes(buf);
        uint actual = TensorBoardSummaryWriter.Crc32C(buf);
        uint expected = ReferenceCrc32C(buf);
        Assert.Equal(expected, actual);

        // Histogram + scalar write smoke test
        using var ms = new MemoryStream();
        using (var writer = TensorBoardSummaryWriter.ToStream(ms))
        {
            var vals = new float[1027];
            var rng = new Random(4705);
            for (int i = 0; i < vals.Length; i++) vals[i] = (float)(rng.NextDouble() * 10.0 - 5.0);
            writer.AddScalar("loss", 0.42, 1);
            writer.AddHistogram("weights", vals, 1);
            writer.AddHistogramWithBuckets("weights_b", vals, new double[] { -2.0, 0.0, 2.0, 5.0 }, 2);
        }
        Assert.True(ms.Length > 100);
    }

    private static uint ReferenceCrc32C(byte[] data)
    {
        uint crc = 0xFFFFFFFFu;
        for (int i = 0; i < data.Length; i++)
        {
            crc ^= data[i];
            for (int k = 0; k < 8; k++)
                crc = (crc & 1) != 0 ? (0x82F63B78u ^ (crc >> 1)) : (crc >> 1);
        }
        return ~crc;
    }
}
