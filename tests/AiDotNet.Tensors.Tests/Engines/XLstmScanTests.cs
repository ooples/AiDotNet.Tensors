using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Correctness tests for the fused xLSTM (mLSTM) scan kernel
/// (<see cref="CpuEngine.XLstmScanForward{T}"/>, issue ooples/AiDotNet#1464).
/// Forward is checked against an independent reference; the custom autodiff backward is checked
/// against central finite differences of sum(output) for every input.
/// </summary>
public class XLstmScanTests
{
    // The official mLSTM in its parallel stabilized form (xLSTM parallel_stabilized_simple, Beck et al. 2024), in
    // float64 and independent of the recurrent kernel: log D[t,s] = sum_{r=s+1..t} log f_r + log i_s, m_t = max_s
    // log D[t,s], C~[t,s] = (q_t . k_s / sqrt(d)) exp(log D[t,s] - m_t), h_t = o_t sum_s C~[t,s] v_s /
    // (max(|sum_s C~[t,s]|, exp(-m_t)) + 1e-6).
    private static double[] ReferenceForward(
        double[] Q, double[] K, double[] V, double[] I, double[] F, double[] O,
        int batch, int seqLen, int modelDim, int numHeads)
    {
        const double eps = 1e-6;
        int headDim = modelDim / numHeads;
        double kappa = 1.0 / Math.Sqrt(headDim);
        var outp = new double[Q.Length];
        var logD = new double[seqLen];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < numHeads; h++)
            {
                int hOff = h * headDim;
                for (int t = 0; t < seqLen; t++)
                {
                    int tOff = (b * seqLen + t) * modelDim + hOff;
                    double m = double.NegativeInfinity;
                    for (int s = 0; s <= t; s++)
                    {
                        double iv = Math.Min(I[(b * seqLen + s) * numHeads + h], 4.85e8);
                        double acc = Math.Log(iv);
                        for (int r = s + 1; r <= t; r++) acc += Math.Log(F[(b * seqLen + r) * numHeads + h]);
                        logD[s] = acc;
                        m = Math.Max(m, acc);
                    }
                    double rowSum = 0.0;
                    var num = new double[headDim];
                    for (int s = 0; s <= t; s++)
                    {
                        int sOff = (b * seqLen + s) * modelDim + hOff;
                        double qk = 0.0;
                        for (int j = 0; j < headDim; j++) qk += Q[tOff + j] * K[sOff + j] * kappa;
                        double c = qk * Math.Exp(logD[s] - m);
                        rowSum += c;
                        for (int di = 0; di < headDim; di++) num[di] += c * V[sOff + di];
                    }
                    double normalizer = Math.Max(Math.Abs(rowSum), Math.Exp(-m)) + eps;
                    double o = O[(b * seqLen + t) * numHeads + h];
                    for (int di = 0; di < headDim; di++) outp[tOff + di] = o * num[di] / normalizer;
                }
            }
        return outp;
    }

    private static double[] Gen(int n, int s, double scale = 0.35)
    {
        var arr = new double[n];
        for (int i = 0; i < n; i++) arr[i] = Math.Sin(0.5 * (i + 1) + 1.5 * s) * scale;
        return arr;
    }

    // i = exp(small), f/o = sigmoid.
    private static double[] GenExp(int n, int s)
    {
        var arr = new double[n];
        for (int i = 0; i < n; i++) arr[i] = Math.Exp(0.3 * Math.Sin(0.5 * (i + 1) + 1.5 * s));
        return arr;
    }
    private static double[] GenSig(int n, int s)
    {
        var arr = new double[n];
        for (int i = 0; i < n; i++) arr[i] = 1.0 / (1.0 + Math.Exp(-Math.Sin(0.5 * (i + 1) + 1.5 * s)));
        return arr;
    }

    private static (Tensor<double> q, Tensor<double> k, Tensor<double> v,
                    Tensor<double> i, Tensor<double> f, Tensor<double> o)
        MakeInputs(int batch, int seqLen, int modelDim, int numHeads, int seed)
    {
        int n = batch * seqLen * modelDim;
        var shape = new[] { batch, seqLen, modelDim };
        // Gates are scalar-per-head: [batch, seqLen, numHeads].
        int gn = batch * seqLen * numHeads;
        var gShape = new[] { batch, seqLen, numHeads };
        return (new Tensor<double>(Gen(n, seed), shape), new Tensor<double>(Gen(n, seed + 1), shape),
                new Tensor<double>(Gen(n, seed + 2), shape), new Tensor<double>(GenExp(gn, seed + 3), gShape),
                new Tensor<double>(GenSig(gn, seed + 4), gShape), new Tensor<double>(GenSig(gn, seed + 5), gShape));
    }

    // Large input gates with a nearly orthogonal query keep |n q| below 1 while exp(m) is large, so the eps * exp(m)
    // term of the official normalizer moves the output by percent, not parts per million.
    private static void MakeStabilizerDominated(Tensor<double> q, Tensor<double> i)
    {
        var qd = q.GetDataArray() ?? throw new InvalidOperationException("q has no host data.");
        for (int idx = 0; idx < qd.Length; idx++) qd[idx] *= 1e-5;
        var id = i.GetDataArray() ?? throw new InvalidOperationException("i has no host data.");
        for (int idx = 0; idx < id.Length; idx++) id[idx] *= idx % 3 == 1 ? 3e4 : 2e3;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Forward_MatchesTheOfficialParallelStabilizedForm(bool stabilizerDominated)
    {
        var engine = new CpuEngine();
        int batch = 2, seqLen = 5, modelDim = 6, numHeads = 2;
        var (q, k, v, i, f, o) = MakeInputs(batch, seqLen, modelDim, numHeads, 17);
        if (stabilizerDominated) MakeStabilizerDominated(q, i);

        var outp = engine.XLstmScanForward(q, k, v, i, f, o, numHeads);
        var expected = ReferenceForward(
            (double[])(object)q.GetDataArray()!, (double[])(object)k.GetDataArray()!,
            (double[])(object)v.GetDataArray()!, (double[])(object)i.GetDataArray()!,
            (double[])(object)f.GetDataArray()!, (double[])(object)o.GetDataArray()!,
            batch, seqLen, modelDim, numHeads);

        var got = (double[])(object)outp.GetDataArray()!;
        for (int idx = 0; idx < expected.Length; idx++)
            Assert.True(Math.Abs(got[idx] - expected[idx]) < 1e-12 * Math.Max(1.0, Math.Abs(expected[idx])),
                $"Forward[{idx}] = {got[idx]} vs reference {expected[idx]}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Backward_MatchesFiniteDifferences(bool stabilizerDominated)
    {
        var engine = new CpuEngine();
        int batch = 1, seqLen = 4, modelDim = 4, numHeads = 2;
        var (q, k, v, i, f, o) = MakeInputs(batch, seqLen, modelDim, numHeads, 8);
        if (stabilizerDominated) MakeStabilizerDominated(q, i);

        Tensor<double> outp;
        System.Collections.Generic.Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            outp = engine.XLstmScanForward(q, k, v, i, f, o, numHeads);
            grads = tape.ComputeGradients(outp, new[] { q, k, v, i, f, o });
        }

        const double eps = 1e-6;
        foreach (var input in new[] { q, k, v, i, f, o })
        {
            var data = (double[])(object)input.GetDataArray()!;
            var grad = grads[input];
            for (int idx = 0; idx < data.Length; idx++)
            {
                double orig = data[idx];
                double step = eps * Math.Max(1.0, Math.Abs(orig));
                data[idx] = orig + step;
                double sp = SumForward(engine, q, k, v, i, f, o, numHeads);
                data[idx] = orig - step;
                double sm = SumForward(engine, q, k, v, i, f, o, numHeads);
                data[idx] = orig;
                double numeric = (sp - sm) / (2.0 * step);
                double analytic = grad.GetFlat(idx);
                double tol = (stabilizerDominated ? 1e-10 : 1e-5) + 2e-4 * Math.Abs(analytic);
                Assert.True(Math.Abs(numeric - analytic) < tol,
                    $"grad mismatch at element {idx}: analytic={analytic}, finite-diff={numeric}");
            }
        }
    }

    private static double SumForward(
        CpuEngine engine, Tensor<double> q, Tensor<double> k, Tensor<double> v,
        Tensor<double> i, Tensor<double> f, Tensor<double> o, int numHeads)
    {
        var outp = engine.XLstmScanForward(q, k, v, i, f, o, numHeads);
        var data = (double[])(object)outp.GetDataArray()!;
        double s = 0.0;
        for (int idx = 0; idx < data.Length; idx++) s += data[idx];
        return s;
    }
}
