#if !NET462
using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;
using AiDotNet.Tensors.Helpers.Autotune.TunedKernels;
using AiDotNet.Tensors.Tests.Helpers.Autotune;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Every OpenCL tuned-kernel candidate (#1114: the established reference and each generated variant) against a CPU
/// reference computed in double, over shapes that straddle the lane and tile boundaries; plus the registry seam end
/// to end through the public backend API. The OpenCL port of CudaTunedKernelTests.
/// </summary>
[Collection(TunedKernelRegistryCollection.Name)]
public sealed class OpenClTunedKernelTests
{
    private const double Tolerance = 2e-5;

    // rows x columns: degenerate, ragged, exactly a lane count, one past it, multi-pass rows, and the parity shapes.
    private static readonly (int Rows, int N)[] Shapes =
    {
        (1, 1), (3, 5), (7, 8), (9, 16), (17, 31), (33, 32), (31, 33), (5, 64), (65, 65), (11, 100),
        (129, 257), (3, 511), (2, 1024), (2048, 64), (8192, 32),
    };

    private static float[] Values(int count, int seed, float scale = 1f)
    {
        var rng = new Random(seed);
        var a = new float[count];
        for (int i = 0; i < count; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        return a;
    }

    // termScale: the magnitude of the terms an output is a difference of. An output that cancels to (near) zero, such as
    // LayerNorm's dx on a one-column row, is only accurate relative to those terms, not to its own value.
    private static void AssertClose(float[] expected, float[] actual, int count, string what, double termScale = 1e-30)
    {
        double scale = termScale;
        for (int i = 0; i < count; i++) scale = Math.Max(scale, Math.Abs(expected[i]));
        for (int i = 0; i < count; i++)
        {
            double err = Math.Abs((double)actual[i] - expected[i]) / scale;
            Assert.True(err <= Tolerance, $"{what}: index {i} expected {expected[i]} actual {actual[i]} (rel {err:E2})");
        }
    }

    private static OpenClBackend RequireBackend()
    {
        Skip.IfNot(OpenClBackend.IsGpuAvailable, "Requires an OpenCL GPU.");
        var backend = new OpenClBackend();
        if (!backend.IsAvailable)
        {
            backend.Dispose();
            Skip.If(true, "Requires an OpenCL GPU.");
        }
        return backend;
    }

    private static IEnumerable<ITunedKernelCandidate<TArgs>> All<TArgs>(TunedKernelSlot<TArgs> slot) where TArgs : struct =>
        slot.CandidateIds.Select(id => slot.Candidate(id)).OfType<ITunedKernelCandidate<TArgs>>();

    // The candidates a loop checks for this shape. Never empty, and always including the reference (the slot's first
    // candidate): a regression that made nothing applicable would otherwise leave the loop body unrun and the test green.
    private static List<ITunedKernelCandidate<TArgs>> Applicable<TArgs>(TunedKernelSlot<TArgs> slot, TunedShape shape) where TArgs : struct
    {
        var list = All(slot).Where(c => c.IsApplicable(shape)).ToList();
        Assert.True(list.Count > 0, $"no {slot.Op} candidate is applicable to {shape}");
        Assert.Contains(list, c => string.Equals(c.Id, slot.CandidateIds[0], StringComparison.Ordinal));
        return list;
    }

    [SkippableFact]
    public void Softmax_EveryCandidate_MatchesCpu()
    {
        using var backend = RequireBackend();
        foreach (var (rows, n) in Shapes)
        {
            float[] x = Values(rows * n, rows * 31 + n, 6f);
            var expected = new float[x.Length];
            for (int r = 0; r < rows; r++)
            {
                double m = double.NegativeInfinity, s = 0;
                for (int i = 0; i < n; i++) m = Math.Max(m, x[r * n + i]);
                for (int i = 0; i < n; i++) s += Math.Exp(x[r * n + i] - m);
                for (int i = 0; i < n; i++) expected[r * n + i] = (float)(Math.Exp(x[r * n + i] - m) / s);
            }
            using var input = backend.AllocateBuffer(x);
            using var output = backend.AllocateBuffer(x.Length);
            var shape = TunedShape.Of2(TunedKernelDType.Float32, rows, n);
            var args = new TunedSoftmaxArgs(input, output, rows, n);
            foreach (var c in Applicable(backend.SoftmaxSlot, shape))
            {
                c.Execute(args);
                backend.Synchronize();
                AssertClose(expected, backend.DownloadBuffer(output), x.Length, $"{c.Id} {rows}x{n}");
            }
        }
    }

    [SkippableFact]
    public void SoftmaxBackward_EveryCandidate_MatchesCpu()
    {
        using var backend = RequireBackend();
        foreach (var (rows, n) in Shapes)
        {
            float[] y = Values(rows * n, 5 + rows, 1f).Select(Math.Abs).ToArray();
            float[] dy = Values(rows * n, 7 + n, 1f);
            var expected = new float[y.Length];
            for (int r = 0; r < rows; r++)
            {
                double dot = 0;
                for (int i = 0; i < n; i++) dot += (double)dy[r * n + i] * y[r * n + i];
                for (int i = 0; i < n; i++) expected[r * n + i] = (float)(y[r * n + i] * (dy[r * n + i] - dot));
            }
            using var yb = backend.AllocateBuffer(y);
            using var dyb = backend.AllocateBuffer(dy);
            using var dx = backend.AllocateBuffer(y.Length);
            var shape = TunedShape.Of2(TunedKernelDType.Float32, rows, n);
            var args = new TunedSoftmaxBackwardArgs(dyb, yb, dx, rows, n);
            foreach (var c in Applicable(backend.SoftmaxBackwardSlot, shape))
            {
                c.Execute(args);
                backend.Synchronize();
                AssertClose(expected, backend.DownloadBuffer(dx), y.Length, $"{c.Id} {rows}x{n}");
            }
        }
    }

    [SkippableFact]
    public void LayerNormForwardAndBackward_EveryCandidate_MatchesCpu()
    {
        using var backend = RequireBackend();
        const float eps = 1e-5f;
        foreach (var (rows, n) in Shapes)
        {
            float[] x = Values(rows * n, 11 + rows, 3f);
            float[] gamma = Values(n, 13 + n, 1f);
            float[] beta = Values(n, 17 + n, 1f);
            float[] dy = Values(rows * n, 19 + rows, 1f);
            var mean = new float[rows];
            var inv = new float[rows];
            var y = new float[rows * n];
            var dx = new float[rows * n];
            var dGamma = new float[n];
            var dBeta = new float[n];
            var dGammaD = new double[n];
            var dBetaD = new double[n];
            double dxTermScale = 1e-30; // max over rows of invStd * |dy * gamma|: dx is a difference of such terms
            for (int r = 0; r < rows; r++)
            {
                double m = 0, v = 0;
                for (int i = 0; i < n; i++) m += x[r * n + i];
                m /= n;
                for (int i = 0; i < n; i++) v += (x[r * n + i] - m) * (x[r * n + i] - m);
                double iv = 1.0 / Math.Sqrt(v / n + eps);
                mean[r] = (float)m;
                inv[r] = (float)iv;
                double sumDy = 0, sumDyXmu = 0;
                for (int i = 0; i < n; i++)
                {
                    double xhat = (x[r * n + i] - m) * iv;
                    y[r * n + i] = (float)(gamma[i] * xhat + beta[i]);
                    double g = (double)dy[r * n + i] * gamma[i];
                    dxTermScale = Math.Max(dxTermScale, Math.Abs(g) * iv);
                    sumDy += g;
                    sumDyXmu += g * (x[r * n + i] - m);
                    dGammaD[i] += dy[r * n + i] * xhat;
                    dBetaD[i] += dy[r * n + i];
                }
                for (int i = 0; i < n; i++)
                {
                    double xmu = x[r * n + i] - m;
                    double g = (double)dy[r * n + i] * gamma[i];
                    dx[r * n + i] = (float)(iv * (g - (sumDy + xmu * iv * iv * sumDyXmu) / n));
                }
            }
            for (int i = 0; i < n; i++) { dGamma[i] = (float)dGammaD[i]; dBeta[i] = (float)dBetaD[i]; }

            using var xb = backend.AllocateBuffer(x);
            using var gb = backend.AllocateBuffer(gamma);
            using var bb = backend.AllocateBuffer(beta);
            using var dyb = backend.AllocateBuffer(dy);
            using var yb = backend.AllocateBuffer(rows * n);
            using var mb = backend.AllocateBuffer(rows);
            using var ib = backend.AllocateBuffer(rows);
            using var dxb = backend.AllocateBuffer(rows * n);
            using var dgb = backend.AllocateBuffer(n);
            using var dbb = backend.AllocateBuffer(n);
            var shape = TunedShape.Of2(TunedKernelDType.Float32, rows, n);

            var fwd = new TunedLayerNormArgs(xb, yb, gb, bb, mb, ib, rows, n, eps);
            foreach (var c in Applicable(backend.LayerNormSlot, shape))
            {
                c.Execute(fwd);
                backend.Synchronize();
                AssertClose(y, backend.DownloadBuffer(yb), y.Length, $"{c.Id} y {rows}x{n}");
                AssertClose(mean, backend.DownloadBuffer(mb), rows, $"{c.Id} mean {rows}x{n}");
                AssertClose(inv, backend.DownloadBuffer(ib), rows, $"{c.Id} invStd {rows}x{n}");
            }

            // Backward uses the CPU statistics so each kernel is checked in isolation.
            using var mcpu = backend.AllocateBuffer(mean);
            using var icpu = backend.AllocateBuffer(inv);
            var bwd = new TunedNormBackwardArgs(dyb, xb, gb, mcpu, icpu, dxb, null, rows, n);
            foreach (var c in Applicable(backend.LayerNormBackwardSlot, shape))
            {
                c.Execute(bwd);
                backend.Synchronize();
                AssertClose(dx, backend.DownloadBuffer(dxb), dx.Length, $"{c.Id} dx {rows}x{n}", dxTermScale);
            }
            var par = new TunedNormBackwardArgs(dyb, xb, null, mcpu, icpu, dgb, dbb, rows, n);
            foreach (var c in Applicable(backend.LayerNormGradParametersSlot, shape))
            {
                c.Execute(par);
                backend.Synchronize();
                AssertClose(dGamma, backend.DownloadBuffer(dgb), n, $"{c.Id} dGamma {rows}x{n}");
                AssertClose(dBeta, backend.DownloadBuffer(dbb), n, $"{c.Id} dBeta {rows}x{n}");
            }
        }
    }

    /// <summary>
    /// A command queued after LayerNorm's input gradient must see that gradient. The reference once bound the gradient
    /// buffer to the kernel's unused gradGamma / gradBeta arguments as well, and the AMD driver then let a following
    /// copy read the buffer before the kernel's writes landed: a compiled training step read last step's (or the
    /// zero-filled) gradient through LayerNorm. Nothing here waits between the launch and the copy.
    /// </summary>
    [SkippableFact]
    public void LayerNormBackward_EveryCandidate_IsVisibleToTheNextQueuedCommand()
    {
        using var backend = RequireBackend();
        const int rows = 24, n = 4;
        const float sentinel = 7f;
        float[] x = Values(rows * n, 23, 3f), gamma = Values(n, 29, 1f), dy = Values(rows * n, 31, 1f);
        var mean = new float[rows];
        var inv = new float[rows];
        var dx = new float[rows * n];
        double dxTermScale = 1e-30;
        for (int r = 0; r < rows; r++)
        {
            double m = 0, v = 0;
            for (int i = 0; i < n; i++) m += x[r * n + i];
            m /= n;
            for (int i = 0; i < n; i++) v += (x[r * n + i] - m) * (x[r * n + i] - m);
            double iv = 1.0 / Math.Sqrt(v / n + 1e-5);
            mean[r] = (float)m;
            inv[r] = (float)iv;
            double sumDy = 0, sumDyXmu = 0;
            for (int i = 0; i < n; i++)
            {
                double g = (double)dy[r * n + i] * gamma[i];
                dxTermScale = Math.Max(dxTermScale, Math.Abs(g) * iv);
                sumDy += g;
                sumDyXmu += g * (x[r * n + i] - m);
            }
            for (int i = 0; i < n; i++)
            {
                double xmu = x[r * n + i] - m;
                dx[r * n + i] = (float)(iv * ((double)dy[r * n + i] * gamma[i] - (sumDy + xmu * iv * iv * sumDyXmu) / n));
            }
        }

        using var xb = backend.AllocateBuffer(x);
        using var gb = backend.AllocateBuffer(gamma);
        using var dyb = backend.AllocateBuffer(dy);
        using var mb = backend.AllocateBuffer(mean);
        using var ib = backend.AllocateBuffer(inv);
        using var dxb = backend.AllocateBuffer(rows * n);
        using var dgb = backend.AllocateBuffer(n);
        using var dbb = backend.AllocateBuffer(n);
        using var copy = backend.AllocateBuffer(rows * n);
        // Unrelated work ahead of the launch keeps the queue busy, so a copy that does not wait for the kernel runs first.
        const int busyCount = 1 << 24;
        using var busy = backend.AllocateBuffer(busyCount);

        void Check(string what, Action launch)
        {
            backend.Fill(dxb, sentinel, rows * n);
            backend.Fill(copy, -sentinel, rows * n);
            for (int k = 0; k < 8; k++) backend.Fill(busy, k, busyCount);
            launch();
            backend.Copy(dxb, copy, rows * n);
            AssertClose(dx, backend.DownloadBuffer(copy), dx.Length, $"{what} dx copied straight after the launch", dxTermScale);
        }

        var bwd = new TunedNormBackwardArgs(dyb, xb, gb, mb, ib, dxb, null, rows, n);
        foreach (var c in Applicable(backend.LayerNormBackwardSlot, TunedShape.Of2(TunedKernelDType.Float32, rows, n)))
            Check(c.Id, () => c.Execute(bwd));
        // The public entry, as a training step calls it: the input gradient, then the affine gradients.
        Check("LayerNormBackward", () => backend.LayerNormBackward(dyb, xb, gb, mb, ib, dxb, dgb, dbb, rows, n, 1e-5f));
    }

    [SkippableFact]
    public void RmsNormGradGamma_EveryCandidate_MatchesCpu()
    {
        using var backend = RequireBackend();
        foreach (var (rows, n) in Shapes)
        {
            float[] x = Values(rows * n, 23 + rows, 2f);
            float[] dy = Values(rows * n, 29 + n, 1f);
            float[] rms = Values(rows, 31, 1f).Select(v => Math.Abs(v) + 0.5f).ToArray();
            var expected = new float[n];
            for (int i = 0; i < n; i++)
            {
                double s = 0;
                for (int r = 0; r < rows; r++) s += (double)dy[r * n + i] * x[r * n + i] / rms[r];
                expected[i] = (float)s;
            }
            using var xb = backend.AllocateBuffer(x);
            using var dyb = backend.AllocateBuffer(dy);
            using var rb = backend.AllocateBuffer(rms);
            using var dgb = backend.AllocateBuffer(n);
            var shape = TunedShape.Of2(TunedKernelDType.Float32, rows, n);
            var args = new TunedNormBackwardArgs(dyb, xb, null, rb, null, dgb, null, rows, n);
            foreach (var c in Applicable(backend.RmsNormGradGammaSlot, shape))
            {
                c.Execute(args);
                backend.Synchronize();
                AssertClose(expected, backend.DownloadBuffer(dgb), n, $"{c.Id} {rows}x{n}");
            }
        }
    }

    [SkippableFact]
    public void GeneratedVariants_AreCompiled_AndDeterministic()
    {
        using var backend = RequireBackend();
        foreach (string id in backend.SoftmaxSlot.CandidateIds.Skip(1))
            Assert.StartsWith("generated.softmax.lanes", id);
        Assert.Equal(1 + OpenClTunedRowKernels.RowLanes.Length, backend.SoftmaxSlot.CandidateIds.Count);
        // Reference and one generated variant per column-row lane count (OpenCL has no direct-PTX candidate).
        Assert.Equal(1 + OpenClTunedRowKernels.ColumnRowLanes.Length, backend.LayerNormGradParametersSlot.CandidateIds.Count);

        const int rows = 2048, n = 64;
        float[] x = Values(rows * n, 3, 4f);
        using var input = backend.AllocateBuffer(x);
        using var a = backend.AllocateBuffer(x.Length);
        using var b = backend.AllocateBuffer(x.Length);
        var shape = TunedShape.Of2(TunedKernelDType.Float32, rows, n);
        // Every variant applies at d = 64, so a generated kernel that failed to compile (inapplicable) fails here.
        Assert.Equal(backend.SoftmaxSlot.CandidateIds.Count, Applicable(backend.SoftmaxSlot, shape).Count);
        Assert.Equal(backend.LayerNormGradParametersSlot.CandidateIds.Count, Applicable(backend.LayerNormGradParametersSlot, shape).Count);
        foreach (var c in Applicable(backend.SoftmaxSlot, shape))
        {
            Assert.True(c.IsDeterministic);
            c.Execute(new TunedSoftmaxArgs(input, a, rows, n));
            c.Execute(new TunedSoftmaxArgs(input, b, rows, n));
            backend.Synchronize();
            Assert.Equal(backend.DownloadBuffer(a), backend.DownloadBuffer(b));
        }
    }

    [SkippableFact]
    public void PublicSoftmax_ThroughTheRegistry_MatchesTheReferenceAndCachesADecision()
    {
        using var backend = RequireBackend();
        TunedKernelMode? previousMode = TunedKernelPolicy.ModeOverride;
        bool previousPersist = TunedKernelPolicy.PersistDecisions;
        double previousBudget = TunedKernelPolicy.BudgetMilliseconds;
        TunedKernelPolicy.ModeOverride = TunedKernelMode.Tune;
        TunedKernelPolicy.PersistDecisions = false;
        TunedKernelPolicy.BudgetMilliseconds = TunedKernelPolicy.SpentMilliseconds + 60_000;   // the budget is per process: headroom past what earlier tests spent
        try
        {
            // A shape no shipped profile covers: the registry must measure it, and the in-place call must not.
            const int rows = 8192, n = 48;
            float[] x = Values(rows * n, 99, 5f);
            using var input = backend.AllocateBuffer(x);
            using var viaRegistry = backend.AllocateBuffer(x.Length);
            using var viaReference = backend.AllocateBuffer(x.Length);
            backend.Softmax(input, viaRegistry, rows, n);
            (backend.SoftmaxSlot.Candidate("opencl.softmax.group") ?? throw new InvalidOperationException("reference missing")).Execute(new TunedSoftmaxArgs(input, viaReference, rows, n));
            backend.Synchronize();
            AssertClose(backend.DownloadBuffer(viaReference), backend.DownloadBuffer(viaRegistry), x.Length, "registry softmax");
            var decision = Assert.Single(backend.SoftmaxSlot.CachedDecisions);
            Assert.Equal(TunedKernelOp.Softmax, decision.Op);

            // In place: the registry must not measure (a second in-place run would corrupt the data) and the result
            // must equal one reference application.
            using var inPlace = backend.AllocateBuffer(x);
            backend.SoftmaxSlot.InvalidateDecisions();
            backend.Softmax(inPlace, inPlace, rows, n);
            backend.Synchronize();
            AssertClose(backend.DownloadBuffer(viaReference), backend.DownloadBuffer(inPlace), x.Length, "in-place softmax");
            Assert.Empty(backend.SoftmaxSlot.CachedDecisions);
        }
        finally
        {
            TunedKernelPolicy.ModeOverride = previousMode;
            TunedKernelPolicy.PersistDecisions = previousPersist;
            TunedKernelPolicy.BudgetMilliseconds = previousBudget;
        }
    }


    [SkippableFact]
    public void Tuning_ReadbacksAreAttributedToTheRegistry_NotTheOp()
    {
        using var backend = RequireBackend();
        TunedKernelMode? previousMode = TunedKernelPolicy.ModeOverride;
        bool previousPersist = TunedKernelPolicy.PersistDecisions;
        double previousBudget = TunedKernelPolicy.BudgetMilliseconds;
        TunedKernelPolicy.ModeOverride = TunedKernelMode.Tune;
        TunedKernelPolicy.PersistDecisions = false;
        // The budget is a process-wide running total, so tuning in earlier tests must not decide this one.
        TunedKernelPolicy.BudgetMilliseconds = TunedKernelPolicy.SpentMilliseconds + 60_000;   // the budget is per process: headroom past what earlier tests spent
        TunedKernelPolicy.ResetBudget();
        try
        {
            // A shape no profile covers, so the slot measures it (and snapshots candidate outputs to the host).
            const int rows = 777, n = 40;
            float[] x = Values(rows * n, 5, 3f);
            using var input = backend.AllocateBuffer(x);
            using var output = backend.AllocateBuffer(x.Length);
            backend.SoftmaxSlot.InvalidateDecisions();
            long tuningBefore = GpuLaunchProbe.TuningReadbacks;
            // Thread-scoped: transfers other test classes make in parallel do not land in it.
            using var scope = AiDotNet.Tensors.Engines.Diagnostics.GpuResidencyScope.Begin();
            backend.Softmax(input, output, rows, n);
            var reason = Assert.Single(backend.SoftmaxSlot.CachedDecisions).Reason;
            Assert.True(reason is TunedKernelDecisionReason.Tuned or TunedKernelDecisionReason.ReferenceWon or TunedKernelDecisionReason.Inconclusive, $"measured decision expected, got {reason}");
            Assert.True(GpuLaunchProbe.TuningReadbacks > tuningBefore, "the gate snapshots candidate outputs, so tuning must read back");
            Assert.Equal(0, scope.Downloads);
        }
        finally
        {
            TunedKernelPolicy.ModeOverride = previousMode;
            TunedKernelPolicy.PersistDecisions = previousPersist;
            TunedKernelPolicy.BudgetMilliseconds = previousBudget;
        }
    }
#if NET6_0_OR_GREATER // the shared check lives in MetalTunedKernelTests
    [SkippableFact]
    public void PublicLayerNormAndRmsNormBackward_MatchTheCpu()
    {
        using var backend = RequireBackend();
        MetalTunedKernelTests.CheckPublicNormBackward(backend);
    }
#endif

    /// <summary>
    /// conv2d_smallc's local filter array is ws[SC_OB * SC_MAX_TAPS] and its launch grid is SC_OB channels a group: the
    /// C# limits the dispatcher admits and launches by must be the kernel's own, or a larger filter overflows local
    /// memory and the grid stops matching the kernel.
    /// </summary>
    [Fact]
    public void SmallChannelLimits_MatchTheKernelSource()
    {
        string source = AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels.WinogradFusedKernels.Source;
        Assert.Contains("#define SC_OB " + AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels.WinogradFusedKernels.SmallChannelBlock + "\n",
            source.Replace("\r\n", "\n"));
        Assert.Contains("#define SC_MAX_TAPS " + AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels.WinogradFusedKernels.SmallChannelMaxTaps + "\n",
            source.Replace("\r\n", "\n"));
        Assert.Contains("#define SC_MAX_KW " + AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels.WinogradFusedKernels.SmallChannelMaxKernelWidth + "\n",
            source.Replace("\r\n", "\n"));
        Assert.Contains("#define SC_WG " + AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels.WinogradFusedKernels.SmallChannelGroupSize + "\n",
            source.Replace("\r\n", "\n"));
        // Both small-channel kernels take their group size and staging stride from the macro.
        Assert.DoesNotContain("reqd_work_group_size(64, 1, 1)", source.Substring(source.IndexOf("#define SC_WG", System.StringComparison.Ordinal)));
    }

    // (batch, Cin, H, W, Cout, k, stride, pad, dilation): Winograd's 3x3/s1, 1x1, 5x5, strided, dilated, batched.
    private static readonly (int B, int C, int H, int W, int O, int K, int S, int P, int D)[] ConvShapes =
    {
        (1, 3, 8, 8, 4, 3, 1, 1, 1), (2, 4, 9, 7, 5, 3, 1, 0, 1), (1, 8, 6, 6, 3, 1, 1, 0, 1),
        (2, 3, 11, 10, 2, 5, 2, 2, 1), (1, 2, 12, 12, 3, 3, 1, 2, 2), (3, 5, 7, 9, 6, 3, 2, 1, 1),
        (2, 6, 5, 4, 7, 1, 1, 0, 1),   // a 1x1 convolution over a batch: the batch-shared pointwise route
        // Few (tile, output channel) groups over many channels: fused Winograd splits the channels (2 layers of 40 and
        // 32; 3 layers of 40, 40 and 20) and sums the partial outputs before the epilogue. The first is a single group
        // (32 output channels, one tile), so it splits in two on every device, one compute unit included.
        (2, 72, 2, 2, 32, 3, 1, 1, 1), (3, 100, 3, 5, 9, 3, 1, 1, 1),
        // 1x1 through conv1x1_rb128v: K split three ways over a one-tile grid (72, 72 and 56 channels); a 2 x 2 tile grid
        // crossing image boundaries inside a tile; an odd pixel count (15), which the route declines.
        (2, 200, 2, 2, 5, 1, 1, 0, 1), (3, 20, 8, 8, 130, 1, 1, 0, 1), (2, 6, 5, 3, 4, 1, 1, 0, 1),
        // A strided stem over three channels into 37 outputs: three 16-channel blocks, the last partial.
        (2, 3, 9, 7, 37, 3, 2, 1, 1),
        // 1 x 1 maps through half-padded odd filters: only the centre tap reads the image (the centre-tap GEMM route).
        (3, 20, 1, 1, 9, 3, 1, 1, 1), (2, 6, 1, 1, 5, 5, 1, 2, 1),
        // 2 x 2 and 2 x 1 maps through a half-padded 3 x 3 filter: every output reads every input (the small-map GEMM).
        (3, 7, 2, 2, 11, 3, 1, 1, 1), (2, 5, 2, 1, 6, 3, 1, 1, 1),
        // The same at stride 2 into a 1 x 1 output (ResNet's last-stage downsampling 3 x 3 at a 32 x 32 input).
        (2, 6, 2, 2, 7, 3, 2, 1, 1),
    };

    [SkippableFact]
    public void Conv2DForward_EveryCandidate_MatchesCpu()
    {
        using var backend = RequireBackend();
        foreach (var (bt, c, h, w, o, k, s, p, d) in ConvShapes)
        {
            int oh = (h + 2 * p - d * (k - 1) - 1) / s + 1, ow = (w + 2 * p - d * (k - 1) - 1) / s + 1;
            float[] x = Values(bt * c * h * w, bt * 13 + k, 2f), wt = Values(o * c * k * k, o * 7 + s, 1f);
            var expected = new float[bt * o * oh * ow];
            for (int b = 0; b < bt; b++)
                for (int co = 0; co < o; co++)
                    for (int y = 0; y < oh; y++)
                        for (int z = 0; z < ow; z++)
                        {
                            double acc = 0;
                            for (int ci = 0; ci < c; ci++)
                                for (int kh = 0; kh < k; kh++)
                                    for (int kw = 0; kw < k; kw++)
                                    {
                                        int ih = y * s - p + kh * d, iw = z * s - p + kw * d;
                                        if (ih < 0 || ih >= h || iw < 0 || iw >= w) continue;
                                        acc += (double)x[((b * c + ci) * h + ih) * w + iw] * wt[((co * c + ci) * k + kh) * k + kw];
                                    }
                            expected[((b * o + co) * oh + y) * ow + z] = (float)acc;
                        }
            using var xb = backend.AllocateBuffer(x);
            using var wb = backend.AllocateBuffer(wt);
            using var yb = backend.AllocateBuffer(expected.Length);
            var args = new TunedConv2DArgs(xb, wb, yb, bt, c, h, w, o, oh, ow, k, k, s, s, p, p, d, d);
            foreach (var cand in Applicable(backend.Conv2DForwardSlot, args.Shape()))
            {
                cand.Execute(args);
                backend.Synchronize();
                AssertClose(expected, backend.DownloadBuffer(yb), expected.Length, $"{cand.Id} conv {bt}x{c}x{h}x{w} k{k} s{s} p{p} d{d}", termScale: 1.0);
            }
            // The same candidates with the convolution's epilogue (ConvEpilogue): each adds the bias and applies ReLU in its
            // output kernel or as passes after it, and must equal the convolution, then the bias add, then the ReLU.
            float[] bias = Values(o, o * 3 + k, 1f);
            using var bb = backend.AllocateBuffer(bias);
            foreach (var (withBias, relu) in new[] { (true, false), (true, true), (false, true) })
            {
                var epilogued = new float[expected.Length];
                for (int i = 0; i < epilogued.Length; i++)
                {
                    float v = withBias ? expected[i] + bias[(i / (oh * ow)) % o] : expected[i];
                    epilogued[i] = relu && v < 0f ? 0f : v;
                }
                var epiArgs = new TunedConv2DArgs(xb, wb, yb, bt, c, h, w, o, oh, ow, k, k, s, s, p, p, d, d,
                    withBias ? bb : null,
                    relu ? AiDotNet.Tensors.Engines.FusedActivationType.ReLU : AiDotNet.Tensors.Engines.FusedActivationType.None);
                foreach (var cand in Applicable(backend.Conv2DForwardSlot, epiArgs.Shape()))
                {
                    cand.Execute(epiArgs);
                    backend.Synchronize();
                    AssertClose(epilogued, backend.DownloadBuffer(yb), expected.Length,
                        $"{cand.Id} conv {bt}x{c}x{h}x{w} k{k} s{s} p{p} d{d} bias={withBias} relu={relu}", termScale: 1.0);
                }
            }
            // Every candidate applies to these small shapes, so a variant that silently dropped out fails here --
            // except the three Winograd routes (F(2x2,3x3) unfused and fused, F(4x4,3x3)), which admit only 3x3 stride-1
            // undilated shapes (WinogradF23Pipeline), the split-K GEMM route, which admits only batch 1, and the batch-shared
            // pointwise route, which admits only a 1x1 stride-1 unpadded convolution over a batch, through CLBlast, and
            // its built-in form, which admits a 1x1 stride-1 unpadded convolution whose pixel count is a multiple of 4.
            bool pointwise = bt > 1 && k == 1 && s == 1 && p == 0 && OpenClBackend.IsClBlastAvailable;
            bool pointwiseRb = k == 1 && s == 1 && p == 0 && oh * ow % 4 == 0;
            // The fused Winograd route also needs its local memory to fit the device (it does not on a 32 KB gfx90c).
            // The small-channel direct route admits at most four input channels.
            bool smallChannel = c <= 4;
            // The centre-tap route admits a 1 x 1 input and output through an odd, undilated, half-padded filter.
            bool centerTap = h == 1 && w == 1 && oh == 1 && ow == 1 && k % 2 == 1 && p == k / 2 && d == 1;
            // The small-map GEMM admits a map of at most 2 x 2 (and more than one pixel) whose every output reads every
            // input through a tap: stride 1, undilated, same-size output, h - 1 <= p <= k - h and likewise across.
            bool smallMap = h <= 2 && w <= 2 && h * w > 1 && d == 1 && EveryPairOnATap(h, oh, s, p, k) && EveryPairOnATap(w, ow, s, p, k);
            Assert.Equal(backend.Conv2DForwardSlot.CandidateIds.Count, Applicable(backend.Conv2DForwardSlot, args.Shape()).Count
                + (k > 7 ? 1 : 0) + (WinogradF23Pipeline.AdmitsShape(args.Shape()) ? (backend.WinogradFusedRunsHere ? 0 : 1) : 3)
                + (bt == 1 ? 0 : 1)
                + (pointwise ? 0 : 1) + (pointwiseRb ? 0 : 1) + (smallChannel ? 0 : 1) + (centerTap ? 0 : 1) + (smallMap ? 0 : 1));
        }
    }
    // The GEMM slot's candidates (the established route, the split-K GEMM and the skinny GEMM) each against a double
    // reference, on shapes that are not tile multiples. The skinny GEMM admits at most 32 rows over a multiple of 4
    // columns: one row tile over four K sub-lanes, two over two, three (a lane idle) and four over K slices, a partial
    // last column block.
    private static bool EveryPairOnATap(int inSize, int outSize, int stride, int pad, int kernel)
    {
        for (int q = 0; q < inSize; q++)
            for (int o = 0; o < outSize; o++)
                if (q - o * stride + pad < 0 || q - o * stride + pad >= kernel) return false;
        return true;
    }

    // The GEMM slot's default for a product it could not settle by measurement: split-K for a transformer's tall
    // projections, the skinny GEMM for a deep linear layer over a small batch, the reference otherwise.
    [Theory]
    [InlineData(8320, 768, 192, "opencl.gemm.rb_splitk")]
    [InlineData(8320, 192, 768, "opencl.gemm.rb_splitk")]
    [InlineData(2080, 576, 192, "opencl.gemm.rb_splitk")]
    [InlineData(1024, 1024, 1024, null)]
    [InlineData(8320, 1024, 192, null)]
    [InlineData(32, 4096, 4096, "opencl.gemm.skinny")]
    [InlineData(8, 4096, 1024, "opencl.gemm.skinny")]
    [InlineData(32, 4096, 512, null)]
    [InlineData(32, 10, 4096, null)]
    [InlineData(128, 4096, 4096, null)]
    [InlineData(8320, 2048, 192, null)]
    public void Gemm_UntunedPreference_FollowsTheMeasuredRegimes(int m, int n, int k, string? expected)
    {
        var preference = OpenClBackend.GemmUntunedPreference(m, n, k);
        if (expected is null) Assert.Null(preference);
        else Assert.Equal(expected, Assert.Single(preference ?? System.Array.Empty<string>()));
    }

    [SkippableFact]
    public void Gemm_EveryCandidate_MatchesCpu()
    {
        using var backend = RequireBackend();
        foreach (var (m, n, k) in new[]
        {
            (1, 7, 300), (65, 192, 192), (33, 70, 129), (130, 257, 64), (3, 5, 2000),
            (1, 12, 300), (9, 8, 64), (19, 1028, 700), (32, 260, 1500),
        })
        {
            float[] a = Values(m * k, m + k), b = Values(k * n, n + 3);
            var expected = new float[m * n];
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double acc = 0;
                    for (int p = 0; p < k; p++) acc += (double)a[i * k + p] * b[p * n + j];
                    expected[i * n + j] = (float)acc;
                }
            using var ab = backend.AllocateBuffer(a);
            using var bb = backend.AllocateBuffer(b);
            using var cb = backend.AllocateBuffer(m * n);
            var args = new TunedGemmArgs(ab, bb, cb, m, n, k);
            var candidates = Applicable(backend.GemmSlot, args.Shape());
            bool skinny = m <= 32 && n % 4 == 0;
            Assert.Equal(backend.GemmSlot.CandidateIds.Count, candidates.Count + (skinny ? 0 : 1));
            foreach (var cand in candidates)
            {
                cand.Execute(args);
                backend.Synchronize();
                AssertClose(expected, backend.DownloadBuffer(cb), expected.Length, $"{cand.Id} gemm {m}x{n}x{k}", termScale: 1.0);
            }
        }
    }
}
#endif