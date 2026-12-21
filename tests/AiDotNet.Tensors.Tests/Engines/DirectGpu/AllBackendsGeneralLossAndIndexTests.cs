// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
#endif
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

public sealed class AllBackendsGeneralLossAndIndexTests
{
    private static readonly string[] ExpectedKernelNames =
    {
        "softmax_xent_rows",
        "softmax_xent_total",
        "softmax_xent_backward",
        "mse_loss_mean",
        "mse_loss_backward_fused",
        "gather_class_values",
        "scatter_class_grad",
        "embedding_forward_float_ids",
        "embedding_backward_float_ids",
        "embedding_float_ids_sort_init",
        "embedding_float_ids_sort_step",
        "embedding_float_ids_links_from_sorted",
        "embedding_backward_float_ids_det",
    };

    [Fact]
    public void AllSixBackends_ImplementGeneralLossAndIndexInterfaces()
    {
        var backends = new List<Type>
        {
            typeof(CudaBackend),
            typeof(HipBackend),
            typeof(OpenClBackend),
            typeof(MetalBackend),
            typeof(VulkanBackend),
#if NET7_0_OR_GREATER
            typeof(WebGpuBackend),
#endif
        };

        foreach (var backendType in backends)
        {
            Assert.True(typeof(ISoftmaxCrossEntropyBackend).IsAssignableFrom(backendType),
                $"{backendType.Name} must implement ISoftmaxCrossEntropyBackend.");
            Assert.True(typeof(IFusedMseLossBackend).IsAssignableFrom(backendType),
                $"{backendType.Name} must implement IFusedMseLossBackend.");
            Assert.True(typeof(IFusedIndexKernels).IsAssignableFrom(backendType),
                $"{backendType.Name} must implement IFusedIndexKernels.");
        }
    }

    [Fact]
    public void HipAndOpenClAndMetal_DefineExactMatchingKernelNames()
    {
        Assert.Equal(ExpectedKernelNames, HipGeneralLossAndIndexKernels.GetKernelNames());
        Assert.Equal(ExpectedKernelNames, OpenClGeneralLossAndIndexKernels.GetKernelNames());
        Assert.Equal(ExpectedKernelNames, MetalGeneralLossAndIndexKernels.GetKernelNames());

        string hipSrc = HipGeneralLossAndIndexKernels.GetSource();
        string oclSrc = OpenClGeneralLossAndIndexKernels.GetSource();
        string mtlSrc = MetalGeneralLossAndIndexKernels.GetSource();

        foreach (string name in ExpectedKernelNames)
        {
            Assert.Contains($"void {name}(", hipSrc, StringComparison.Ordinal);
            Assert.Contains($"void {name}(", oclSrc, StringComparison.Ordinal);
            Assert.Contains($"kernel void {name}(", mtlSrc, StringComparison.Ordinal);
        }

        var hipEntry = HipBackend.EnumerateKernelSources("gfx942")
            .Single(e => e.Module == "general_loss_and_index");
        Assert.False(hipEntry.UseFastMath);
        Assert.Equal(ExpectedKernelNames, hipEntry.KernelNames.ToArray());
    }

    [Fact]
    public void VulkanShaders_AreValidGlsl450WithoutReservedIdentifiers()
    {
        var specs = VulkanGeneralLossAndIndexKernels.GetAllSpecs();
        Assert.Equal(ExpectedKernelNames.Length, specs.Length);

        var forbidden = new Regex(@"\b(input|output|flat|sample|active|class|common|filter|partition|patch)\b",
            RegexOptions.None, TimeSpan.FromSeconds(1));

        foreach (var (shader, bindings, pushInts) in specs)
        {
            Assert.StartsWith("#version 450", shader.TrimStart(), StringComparison.Ordinal);
            Assert.Contains("void main()", shader, StringComparison.Ordinal);
            Assert.True(bindings > 0);
            Assert.True(pushInts > 0);
            Assert.False(forbidden.IsMatch(shader), $"Vulkan shader uses reserved GLSL keyword: {forbidden.Match(shader).Value}");
        }
    }

#if NET7_0_OR_GREATER
    [Fact]
    public void WebGpuShaders_DefineAllEntryPointsWithWorkgroupSize256()
    {
        Assert.Equal(ExpectedKernelNames, WebGpuGeneralLossAndIndexKernels.GetKernelNames());
        foreach (string name in ExpectedKernelNames)
        {
            string src = WebGpuGeneralLossAndIndexKernels.SourceFor(name);
            Assert.Contains("@compute @workgroup_size(256)", src, StringComparison.Ordinal);
            Assert.Contains($"fn {name}(", src, StringComparison.Ordinal);
        }
    }
#endif

    [SkippableFact]
    public void OpenClBackend_WhenAvailable_MatchesReferenceOnGeneralLossAndIndex()
    {
        Skip.If(string.Equals(Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES"), string.Empty, StringComparison.Ordinal),
            "GPU backends disabled via empty CUDA_VISIBLE_DEVICES.");
        OpenClBackend? backend = null;
        try
        {
            backend = new OpenClBackend();
            Skip.If(!backend.IsAvailable, "OpenCL backend is not available on this host.");

            var xent = (ISoftmaxCrossEntropyBackend)backend;
            const int rows = 5, cols = 7;
            var rng = new Random(42);
            var logits = new float[rows * cols];
            var target = new float[rows * cols];
            for (int i = 0; i < logits.Length; i++) logits[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            // Row 2 is intentionally unsupervised (all zeros).
            for (int r = 0; r < rows; r++)
            {
                if (r == 2) continue;
                float sum = 0f;
                for (int c = 0; c < cols; c++)
                {
                    float v = (float)(rng.NextDouble() + 0.1);
                    target[r * cols + c] = v;
                    sum += v;
                }
                for (int c = 0; c < cols; c++) target[r * cols + c] /= sum;
            }

            double expectedLoss = 0;
            int supervised = 0;
            var expectedDz = new double[rows * cols];
            for (int r = 0; r < rows; r++)
            {
                double mx = double.NegativeInfinity;
                for (int c = 0; c < cols; c++) mx = Math.Max(mx, logits[r * cols + c]);
                double se = 0;
                for (int c = 0; c < cols; c++) se += Math.Exp(logits[r * cols + c] - mx);
                double lse = mx + Math.Log(se);
                double tsum = 0, mass = 0;
                for (int c = 0; c < cols; c++)
                {
                    double tv = target[r * cols + c];
                    tsum += tv;
                    mass += Math.Abs(tv);
                    expectedLoss -= tv * (logits[r * cols + c] - lse);
                }
                if (mass > 0) supervised++;
                for (int c = 0; c < cols; c++)
                {
                    double sm = Math.Exp(logits[r * cols + c] - lse);
                    expectedDz[r * cols + c] = sm * tsum - target[r * cols + c];
                }
            }
            int denom = Math.Max(1, supervised);
            expectedLoss /= denom;
            const float gradOutVal = 1.75f;
            for (int i = 0; i < expectedDz.Length; i++) expectedDz[i] *= gradOutVal / denom;

            using var zBuf = backend.AllocateBuffer(logits);
            using var tBuf = backend.AllocateBuffer(target);
            using var stBuf = backend.AllocateBuffer(new float[4 * rows]);
            using var lossBuf = backend.AllocateBuffer(new float[1]);
            using var cntBuf = backend.AllocateBuffer(new float[1]);
            using var goBuf = backend.AllocateBuffer(new[] { gradOutVal });
            using var dzBuf = backend.AllocateBuffer(new float[rows * cols]);

            Assert.True(xent.TrySoftmaxCrossEntropyForward(zBuf, tBuf, stBuf, lossBuf, cntBuf, rows, cols));
            Assert.True(Math.Abs(expectedLoss - backend.DownloadBuffer(lossBuf)[0]) < 1e-4);
            Assert.Equal((float)denom, backend.DownloadBuffer(cntBuf)[0]);

            Assert.True(xent.TrySoftmaxCrossEntropyBackward(zBuf, tBuf, stBuf, cntBuf, goBuf, dzBuf, rows, cols, add: false));
            float[] gotDz = backend.DownloadBuffer(dzBuf);
            for (int i = 0; i < gotDz.Length; i++)
                Assert.True(Math.Abs(expectedDz[i] - gotDz[i]) < 1e-4, $"dz[{i}] mismatch");

            Assert.True(xent.TrySoftmaxCrossEntropyBackward(zBuf, tBuf, stBuf, cntBuf, goBuf, dzBuf, rows, cols, add: true));
            float[] gotDz2 = backend.DownloadBuffer(dzBuf);
            for (int i = 0; i < gotDz2.Length; i++)
                Assert.True(Math.Abs(2.0 * expectedDz[i] - gotDz2[i]) < 2e-4, $"dz add[{i}] mismatch");

            // MSE loss forward + backward
            var mse = (IFusedMseLossBackend)backend;
            double mseRef = 0;
            for (int i = 0; i < logits.Length; i++)
            {
                double d = logits[i] - target[i];
                mseRef += d * d;
            }
            mseRef /= logits.Length;
            using var mseLossBuf = backend.AllocateBuffer(new float[1]);
            using var dpBuf = backend.AllocateBuffer(new float[logits.Length]);
            using var dyBuf = backend.AllocateBuffer(new float[logits.Length]);
            Assert.True(mse.TryMseLoss(zBuf, tBuf, mseLossBuf, logits.Length));
            Assert.True(Math.Abs(mseRef - backend.DownloadBuffer(mseLossBuf)[0]) < 1e-4);
            Assert.True(mse.TryMseLossBackward(zBuf, tBuf, goBuf, dpBuf, dyBuf, logits.Length));
            float[] gotDp = backend.DownloadBuffer(dpBuf);
            float[] gotDy = backend.DownloadBuffer(dyBuf);
            for (int i = 0; i < logits.Length; i++)
            {
                double expDp = 2.0 * (logits[i] - target[i]) * gradOutVal / logits.Length;
                Assert.True(Math.Abs(expDp - gotDp[i]) < 1e-4);
                Assert.True(Math.Abs(-expDp - gotDy[i]) < 1e-4);
            }
            Assert.True(mse.TryMseLossBackward(zBuf, tBuf, goBuf, dpBuf, null, logits.Length));

            // IFusedIndexKernels native round-half-to-even + NaN + deterministic embedding backward
            var fused = (IFusedIndexKernels)backend;
            Assert.True(fused.HasClassGatherKernels);
            Assert.True(fused.HasFloatIdEmbeddingKernels);
            float[] cls = { 2.5f, 1.5f, float.NaN, -1f, 7f };
            int[] expCls = { 2, 2, -1, -1, -1 };
            float[] gRows = { 1.2f, -0.5f, 3.0f, 0.7f, -2.1f };
            using var clsBuf = backend.AllocateBuffer(cls);
            using var gRowsBuf = backend.AllocateBuffer(gRows);
            using var gatheredBuf = backend.AllocateBuffer(new float[rows]);
            using var scatteredBuf = backend.AllocateBuffer(new float[rows * cols]);
            fused.GatherClassValues(zBuf, clsBuf, gatheredBuf, rows, cols);
            float[] gotGathered = backend.DownloadBuffer(gatheredBuf);
            for (int r = 0; r < rows; r++)
                Assert.Equal(expCls[r] < 0 ? 0f : logits[r * cols + expCls[r]], gotGathered[r]);
            fused.ScatterClassGrad(gRowsBuf, clsBuf, scatteredBuf, rows, cols);
            float[] gotScattered = backend.DownloadBuffer(scatteredBuf);
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < cols; c++)
                    Assert.Equal(c == expCls[r] ? gRows[r] : 0f, gotScattered[r * cols + c]);

            const int vocab = 4, dim = 3;
            float[] ids = { 2f, 0.5f, float.NaN, 2.4f, 9f };
            int[] expIds = { 2, 0, -1, 2, -1 };
            var table = new float[vocab * dim];
            for (int i = 0; i < table.Length; i++) table[i] = i * 0.25f - 1f;
            var dOut = new float[ids.Length * dim];
            for (int i = 0; i < dOut.Length; i++) dOut[i] = (i % 5) - 2f;
            using var idBuf = backend.AllocateBuffer(ids);
            using var tblBuf = backend.AllocateBuffer(table);
            using var embBuf = backend.AllocateBuffer(new float[ids.Length * dim]);
            using var dOutBuf = backend.AllocateBuffer(dOut);
            using var gtAtom = backend.AllocateBuffer(new float[vocab * dim]);
            using var gtDet = backend.AllocateBuffer(new float[vocab * dim]);
            using var links = backend.AllocateIntBuffer(FloatIdEmbeddingLinks.Length(ids.Length));

            fused.EmbeddingFromFloatIds(idBuf, tblBuf, embBuf, ids.Length, dim, vocab);
            float[] gotEmb = backend.DownloadBuffer(embBuf);
            for (int i = 0; i < ids.Length; i++)
                for (int d = 0; d < dim; d++)
                    Assert.Equal(expIds[i] < 0 ? 0f : table[expIds[i] * dim + d], gotEmb[i * dim + d]);

            fused.EmbeddingBackwardFromFloatIds(dOutBuf, idBuf, gtAtom, ids.Length, dim, vocab);
            fused.EmbeddingBackwardFromFloatIdsDeterministic(dOutBuf, idBuf, links, gtDet, ids.Length, dim, vocab);
            float[] gotGtAtom = backend.DownloadBuffer(gtAtom);
            float[] gotGtDet = backend.DownloadBuffer(gtDet);
            var expGt = new float[vocab * dim];
            for (int i = 0; i < ids.Length; i++)
                if (expIds[i] >= 0)
                    for (int d = 0; d < dim; d++) expGt[expIds[i] * dim + d] += dOut[i * dim + d];
            for (int i = 0; i < expGt.Length; i++)
            {
                Assert.True(Math.Abs(expGt[i] - gotGtAtom[i]) < 1e-5f);
                Assert.Equal(expGt[i], gotGtDet[i]);
            }
        }
        finally
        {
            backend?.Dispose();
        }
    }

    [SkippableFact]
    public void OpenClBackend_WhenAvailable_DeterministicFloatIdEmbeddingBackward_ManyIds_MatchesAscendingCpuSum()
    {
        Skip.If(string.Equals(Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES"), string.Empty, StringComparison.Ordinal),
            "GPU backends disabled via empty CUDA_VISIBLE_DEVICES.");
        OpenClBackend? backend = null;
        try
        {
            backend = new OpenClBackend();
            Skip.If(!backend.IsAvailable, "OpenCL backend is not available on this host.");
            var fused = (IFusedIndexKernels)backend;
            Assert.True(fused.HasFloatIdEmbeddingKernels);

            // N is not a power of two (padding slots in the sort), ids span many distinct values with repeats, and
            // NaN / negative / out-of-vocab ids share runs that must contribute nothing.
            const int n = 5000, vocab = 1700, dim = 3;
            var rng = new Random(1978);
            var ids = new float[n];
            for (int i = 0; i < n; i++) ids[i] = i % 1777;
            for (int i = n - 1; i > 0; i--)
            {
                int r = rng.Next(i + 1);
                (ids[i], ids[r]) = (ids[r], ids[i]);
            }
            for (int i = 0; i < n; i += 97) ids[i] = float.NaN;
            for (int i = 13; i < n; i += 131) ids[i] = -3f;
            for (int i = 29; i < n; i += 211) ids[i] += 0.3f; // still rounds to the same id
            var dOut = new float[n * dim];
            for (int i = 0; i < dOut.Length; i++) dOut[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            // Reference: each id's rows summed in ascending position order, in float, as the device sums them.
            var expected = new float[vocab * dim];
            for (int i = 0; i < n; i++)
            {
                float f = ids[i];
                if (float.IsNaN(f)) continue;
                int id = (int)Math.Round(f, MidpointRounding.ToEven);
                if (id < 0 || id >= vocab) continue;
                for (int d = 0; d < dim; d++) expected[id * dim + d] += dOut[i * dim + d];
            }

            using var idBuf = backend.AllocateBuffer(ids);
            using var dOutBuf = backend.AllocateBuffer(dOut);
            using var gt = backend.AllocateBuffer(new float[vocab * dim]);
            using var links = backend.AllocateIntBuffer(FloatIdEmbeddingLinks.Length(n));
            fused.EmbeddingBackwardFromFloatIdsDeterministic(dOutBuf, idBuf, links, gt, n, dim, vocab);
            float[] got = backend.DownloadBuffer(gt);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(BitConverter.DoubleToInt64Bits(expected[i]) == BitConverter.DoubleToInt64Bits(got[i]),
                    $"gradTable[{i}]: expected {expected[i]:R}, got {got[i]:R}");
        }
        finally
        {
            backend?.Dispose();
        }
    }
}
