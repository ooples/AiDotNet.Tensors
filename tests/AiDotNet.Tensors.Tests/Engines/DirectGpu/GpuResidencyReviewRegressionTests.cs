using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("VulkanGlobalState")]
public sealed class GpuResidencyReviewRegressionTests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    public GpuResidencyReviewRegressionTests(DirectGpuTensorEngineTestFixture fixture) => _fixture = fixture;

    [SkippableFact]
    public void Clamp_OutputMutation_DoesNotChangeGradient()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var prev = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var x = new Tensor<float>(new float[] { 0f, 2f, -0.5f }, new[] { 3 });
            using var tape = new GradientTape<float>();
            var y = gpu.TensorClamp(x, -1f, 1f);
            y[0] = 1f;
            var g = tape.ComputeGradients(y, new[] { x });
            var dx = g[x].ToArray();
            Assert.Equal(new[] { 1f, 0f, 1f }, dx);
        }
        finally { AiDotNetEngine.Current = prev; }
    }

    [SkippableFact]
    public void Clamp_TransposedInput_Gradient()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var prev = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var b = new Tensor<float>(new float[] { -2, -2, 0, 0, 2, 2 }, new[] { 2, 3 });
            using var tape = new GradientTape<float>();
            var xt = gpu.TensorTranspose(b);
            var y = gpu.TensorClamp(xt, -1f, 1f);
            var g = tape.ComputeGradients(y, new[] { b });
            // logical xt = [[-2,0,2],[-2,0,2]]^T ... gradient on b: mask of |b|<=1
            Assert.Equal(new[] { 0f, 0f, 1f, 1f, 0f, 0f }, g[b].ToArray());
        }
        finally { AiDotNetEngine.Current = prev; }
    }

    [SkippableFact]
    public void SoftmaxCrossEntropy_CreateGraph_SecondOrder()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var prev = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var z = new Tensor<float>(new float[] { 0f, 0f }, new[] { 1, 2 });
            var t = new Tensor<float>(new float[] { 1f, 0f }, new[] { 1, 2 });
            using var tape = new GradientTape<float>();
            var loss = gpu.TensorSoftmaxCrossEntropy(z, t);
            var g1 = tape.ComputeGradients(loss, new[] { z }, createGraph: true);
            var dz = g1[z];
            Assert.Equal(-0.5f, dz.ToArray()[0], 5);
            Assert.Equal(0.5f, dz.ToArray()[1], 5);
            var first = gpu.ReduceSum(gpu.TensorMultiply(dz, new Tensor<float>(new float[] { 1f, 0f }, new[] { 1, 2 })), new[] { 0, 1 }, keepDims: false);
            var g2 = tape.ComputeGradients(first, new[] { z });
            var h = g2[z].ToArray();
            Assert.Equal(0.25f, h[0], 5);
            Assert.Equal(-0.25f, h[1], 5);
        }
        finally { AiDotNetEngine.Current = prev; }
    }

    [SkippableFact]
    public void BroadcastMultiply_Int_IsExact()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var a = new Tensor<int>(new[] { 16777217, 3 }, new[] { 2, 1 });
        var b = new Tensor<int>(new[] { 1, 1 }, new[] { 1, 2 });
        var r = gpu.TensorMultiply(a, b).ToArray();
        Assert.Equal(16777217, r[0]);
    }

    [SkippableFact]
    public void TemperatureSoftmaxTopK_Graph_GivesLogitsGradient()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        Skip.IfNot(gpu.GetBackend() is IKnowledgeDistillationBackend, "Backend has no fused knowledge-distillation kernels.");
        var prev = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var data = new float[] { 0.1f, 1.5f, -0.3f, 0.7f, 2.0f, -1f, 0.2f, 0.4f };
            var logits = new Tensor<float>((float[])data.Clone(), new[] { 2, 4 });
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.Enable())
            {
                var (p, _) = gpu.TensorTemperatureSoftmaxTopK(logits, 2.0, 2);
                _ = gpu.ReduceSum(p, new[] { 0, 1 }, keepDims: false);
                plan = scope.CompileTraining(new[] { logits });
            }
            using (plan)
            {
                plan.Step();
                var got = plan.Gradients[0].ToArray();
                var cpu = new CpuEngine();
                var lc = new Tensor<float>((float[])data.Clone(), new[] { 2, 4 });
                using var tape = new GradientTape<float>();
                var (pc, _) = cpu.TensorTemperatureSoftmaxTopK(lc, 2.0, 2);
                var s = cpu.ReduceSum(pc, new[] { 0, 1 }, keepDims: false);
                var exp = tape.ComputeGradients(s, new[] { lc })[lc].ToArray();
                for (int i = 0; i < exp.Length; i++) Assert.True(Math.Abs(exp[i] - got[i]) < 1e-5f, $"{i}: {got[i]} vs {exp[i]}");
                Assert.Contains(got, v => v != 0f);
            }
        }
        finally { AiDotNetEngine.Current = prev; }
    }

    [SkippableFact]
    public void SetSliceAxis_CloneSharedPeer_Unchanged()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var prev = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var a = new Tensor<float>(new[] { 4, 3 });
            var dst = gpu.TensorAddScalar(a, 1f);   // device-resident result
            var peer = (Tensor<float>)dst.CloneShared();
            var src = gpu.TensorAddScalar(new Tensor<float>(new[] { 3 }), 5f);
            // Through IEngine: the GPU override is an explicit interface implementation.
            ((IEngine)gpu).TensorSetSliceAxis(dst, src, 0, 1);
            var pv = peer.ToArray();
            foreach (var v in pv) Assert.Equal(1f, v);
            var dv = dst.ToArray();
            Assert.Equal(5f, dv[3]);
            Assert.Equal(1f, dv[0]);
        }
        finally { AiDotNetEngine.Current = prev; }
    }

    [SkippableFact]
    public void SoftmaxCrossEntropy_LargeEqualLogits_KeepsLogTwoAndHalfProbabilities()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var prev = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            // rowMax + log(2) rounds back to rowMax in float32 at 2^24: the normalization must stay in shifted coordinates.
            var z = new Tensor<float>(new float[] { 16777216f, 16777216f }, new[] { 1, 2 });
            var t = new Tensor<float>(new float[] { 1f, 0f }, new[] { 1, 2 });
            using var tape = new GradientTape<float>();
            var loss = gpu.TensorSoftmaxCrossEntropy(z, t);
            Assert.Equal((float)Math.Log(2.0), loss.ToArray()[0], 5);
            var dz = tape.ComputeGradients(loss, new[] { z })[z].ToArray();
            Assert.Equal(-0.5f, dz[0], 5);
            Assert.Equal(0.5f, dz[1], 5);
        }
        finally { AiDotNetEngine.Current = prev; }
    }
}
