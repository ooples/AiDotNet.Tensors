using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

public class CudaFusedAttentionKernelTests
{
    [Theory]
    [InlineData(16)]
    [InlineData(32)]
    [InlineData(64)]
    [InlineData(80)]
    [InlineData(96)]
    [InlineData(128)]
    public void KernelManifest_IncludesAllSupportedHeadDims(int headDim)
    {
        string[] names = CudaFusedAttentionKernels.GetKernelNames();
        string source = CudaFusedAttentionKernels.GetSource();

        Assert.Contains($"fa_forward_d{headDim}", names);
        Assert.Contains($"fa_backward_kv_d{headDim}", names);
        Assert.Contains($"fa_backward_q_d{headDim}", names);
        Assert.Contains($"fa_backward_fused_d{headDim}", names);
        Assert.Contains("fa_backward_delta", names);
        Assert.Contains($"FA_INSTANTIATE({headDim})", source);
    }

    [Fact]
    public void AllowTF32_RuntimeToggle_RoundTrips()
    {
        bool original = CudaDispatchPolicy.AllowTF32;
        try
        {
            CudaDispatchPolicy.AllowTF32 = false;
            Assert.False(CudaDispatchPolicy.AllowTF32);
            CudaDispatchPolicy.AllowTF32 = true;
            Assert.True(CudaDispatchPolicy.AllowTF32);
        }
        finally
        {
            CudaDispatchPolicy.AllowTF32 = original;
        }
    }

    [Fact]
    public void LossOps_And_EmbeddingLookup_RecordGradientsOnTape()
    {
        IEngine engine = new CpuEngine();

        var logProbs = new Tensor<float>(new[] { -1.2f, -0.8f, -1.5f, -0.5f }, new[] { 2, 2 });
        var targetProbs = new Tensor<float>(new[] { 0.3f, 0.7f, 0.2f, 0.8f }, new[] { 2, 2 });
        using (var tape = new GradientTape<float>())
        {
            var kl = engine.TensorKLDivLoss(logProbs, targetProbs);
            var grads = tape.ComputeGradients(kl, new[] { logProbs });
            Assert.True(grads.ContainsKey(logProbs));
            float[] g = grads[logProbs].ToArray();
            for (int i = 0; i < g.Length; i++)
            {
                float expected = -targetProbs.ToArray()[i] / logProbs.Length;
                Assert.True(Math.Abs(g[i] - expected) < 1e-5f, $"kl grad[{i}]: expected {expected}, got {g[i]}");
            }
        }

        var embeddings = new Tensor<float>(new[] { 1f, 2f, 3f, 4f, 5f, 6f }, new[] { 3, 2 });
        var indices = new Tensor<int>(new[] { 2, 0 }, new[] { 2 });
        using (var tape = new GradientTape<float>())
        {
            var gathered = engine.TensorEmbeddingLookup(embeddings, indices);
            var loss = engine.ReduceSum(gathered, null);
            var grads = tape.ComputeGradients(loss, new[] { embeddings });
            Assert.True(grads.ContainsKey(embeddings));
            Assert.Equal(new[] { 1f, 1f, 0f, 0f, 1f, 1f }, grads[embeddings].ToArray());
        }

        var q = new Tensor<float>(Enumerable.Range(0, 1 * 2 * 4 * 16).Select(i => (i % 7 - 3) * 0.1f).ToArray(), new[] { 1, 2, 4, 16 });
        var k = new Tensor<float>(Enumerable.Range(0, 1 * 2 * 4 * 16).Select(i => (i % 5 - 2) * 0.1f).ToArray(), new[] { 1, 2, 4, 16 });
        var v = new Tensor<float>(Enumerable.Range(0, 1 * 2 * 4 * 16).Select(i => (i % 9 - 4) * 0.1f).ToArray(), new[] { 1, 2, 4, 16 });
        using (var tape = new GradientTape<float>())
        {
            var attn = engine.TensorScaledDotProductAttention(q, k, v);
            var loss = engine.ReduceSum(attn, null);
            var grads = tape.ComputeGradients(loss, new[] { q, k, v });
            Assert.True(grads.ContainsKey(q));
            Assert.True(grads.ContainsKey(k));
            Assert.True(grads.ContainsKey(v));
        }
    }
}
