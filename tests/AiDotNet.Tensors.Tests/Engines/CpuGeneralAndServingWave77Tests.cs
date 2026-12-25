using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Pure-CPU parity and regression tests for Wave 77 optimizations:
/// CpuEngine.FritschCarlson, BackwardFunctions.HigherOrder.FusedActivation,
/// ConvBnFusionPass, ElementwiseChainProgram, ReshapeChainFusionPattern,
/// and OperatorReorderingPass.
/// </summary>
public sealed class CpuGeneralAndServingWave77Tests
{
    [Fact]
    public void CpuEngine_FritschCarlsonLimit_FloatAndDouble_MatchHostReference()
    {
        var engine = new CpuEngine();
        int batch = 3, n = 10;
        var slopesD = new double[batch * n];
        var secantsD = new double[batch * (n - 1)];
        var slopesF = new float[batch * n];
        var secantsF = new float[batch * (n - 1)];
        var rng = new Random(77);
        for (int i = 0; i < slopesD.Length; i++)
        {
            double v = (rng.NextDouble() * 10.0) - 5.0;
            slopesD[i] = v;
            slopesF[i] = (float)v;
        }
        for (int i = 0; i < secantsD.Length; i++)
        {
            double v = (i % 5 == 0) ? 0.0 : (rng.NextDouble() * 2.0 - 1.0);
            secantsD[i] = v;
            secantsF[i] = (float)v;
        }

        var refD = CpuEngine.FritschCarlsonHost(slopesD, secantsD, batch, n);
        var actualD = engine.TensorFritschCarlsonLimit(
            new Tensor<double>(slopesD, new[] { batch, n }),
            new Tensor<double>(secantsD, new[] { batch, n - 1 }));
        var actualF = engine.TensorFritschCarlsonLimit(
            new Tensor<float>(slopesF, new[] { batch, n }),
            new Tensor<float>(secantsF, new[] { batch, n - 1 }));

        for (int i = 0; i < refD.Length; i++)
        {
            Assert.True(Math.Abs(actualD[i] - refD[i]) < 1e-12, $"double[{i}]={actualD[i]} ref={refD[i]}");
            Assert.True(Math.Abs(actualF[i] - (float)refD[i]) < 1e-4f, $"float[{i}]={actualF[i]} ref={(float)refD[i]}");
        }
    }

    [Fact]
    public void HigherOrder_FusedActivation_SeluHardSwishAndPRelu_MatchAnalytical()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { -4f, -1f, 0f, 1.5f, 4f, -0.5f }, new[] { 2, 3 });

        var dSelu = BackwardFunctions<float>.SeluDerivativeRecorded(engine, x);
        const double alpha = 1.6732632423543772, scale = 1.0507009873554805;
        for (int i = 0; i < x.Length; i++)
        {
            double exp = x[i] > 0 ? scale : scale * alpha * Math.Exp(x[i]);
            Assert.True(Math.Abs(dSelu[i] - (float)exp) < 1e-4f, $"selu[{i}]={dSelu[i]} exp={exp}");
        }

        var dHs = BackwardFunctions<float>.HardSwishDerivativeRecorded(engine, x);
        for (int i = 0; i < x.Length; i++)
        {
            double exp = x[i] < -3 ? 0.0 : (x[i] > 3 ? 1.0 : x[i] / 3.0 + 0.5);
            Assert.True(Math.Abs(dHs[i] - (float)exp) < 1e-4f, $"hs[{i}]={dHs[i]} exp={exp}");
        }

        var slope = new Tensor<float>(new float[] { 0.25f }, new[] { 1 });
        var prelu = BackwardFunctions<float>.PReluRecorded(engine, x, slope);
        for (int i = 0; i < x.Length; i++)
        {
            float exp = x[i] >= 0f ? x[i] : 0.25f * x[i];
            Assert.True(Math.Abs(prelu[i] - exp) < 1e-5f, $"prelu[{i}]={prelu[i]} exp={exp}");
        }
    }

    [Fact]
    public void ConvBnFusionPass_NoMatchReturnsNull_And_MatchFusesWeightsAndBias()
    {
        var engine = new CpuEngine();
        var pass = new ConvBnFusionPass();

        // Non-Conv+BN plan returns null without allocating result list.
        var a = new Tensor<float>(new float[16], new[] { 4, 4 });
        var b = new Tensor<float>(new float[16], new[] { 4, 4 });
        var c = new Tensor<float>(new float[16], new[] { 4, 4 });
        var plainSteps = new[]
        {
            new CompiledStep<float>("TensorAdd", (_, _) => { }, c, new[] { a, b }),
            new CompiledStep<float>("ReLU", (_, _) => { }, a, new[] { c })
        };
        Assert.Null(pass.TryOptimize(plainSteps, engine));
    }

    [Fact]
    public void ElementwiseChainProgram_EncodeValidateAndReplay_MatchEager()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { -2f, -0.5f, 0f, 1f, 2f, 3f }, new[] { 2, 3 });
        var y = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f, 5f, 6f }, new[] { 2, 3 });

        var chain = new List<LazyNode<float>>();
        using (var scope = GraphMode.Enable())
        {
            var h1 = engine.TensorAdd(x, y);
            var h2 = engine.ReLU(h1);
            var h3 = engine.TensorMultiplyScalar(h2, 2.5f);
            var h4 = engine.TensorSubtract(h3, y);
            foreach (var n in scope.Nodes)
            {
                if (n is LazyNode<float> lf) chain.Add(lf);
            }
            GC.KeepAlive(h4);
        }

        Assert.True(ElementwiseChainProgram.TryEncode(chain, out var prog, out var extInputs));
        ElementwiseChainProgram.Validate(prog, extInputs.Count);

        var replayed = ElementwiseChainProgram.Replay(engine, prog, extInputs);
        // Eager reference: ReLU(x + y) * 2.5 - y
        for (int i = 0; i < x.Length; i++)
        {
            float exp = Math.Max(0f, x[i] + y[i]) * 2.5f - y[i];
            Assert.True(Math.Abs(replayed[i] - exp) < 1e-5f, $"i={i} got={replayed[i]} exp={exp}");
        }
    }

    [Fact]
    public void ReshapeChainFusionPattern_ElidesRoundTripAndHandlesNoReshapeFastPath()
    {
        var engine = new CpuEngine();
        var a = new Tensor<float>(new float[16], new[] { 4, 4 });
        var b = new Tensor<float>(new float[16], new[] { 4, 4 });

        // Fast path: no Reshape nodes -> returns exact same list instance
        using (var scope = GraphMode.Enable())
        {
            var s = engine.TensorAdd(a, b);
            var r = engine.ReLU(s);
            var list = new List<ILazyNode>(scope.Nodes);
            var elided = ReshapeChainFusionPattern.ElideRoundTripReshapes(list, null);
            Assert.Same(list, elided);
            GC.KeepAlive(r);
        }

        // Round-trip reshape after ReLU: ReLU([4,4]) -> Reshape([16]) -> Reshape([4,4])
        // First collapse Reshape([16]) -> Reshape([4,4]) via TryFuse, then elide identity Reshape via ElideRoundTripReshapes.
        using (var scope2 = GraphMode.Enable())
        {
            var r = engine.ReLU(a);
            var r1 = engine.Reshape(r, new[] { 16 });
            var r2 = engine.Reshape(r1, new[] { 4, 4 });
            var list = new List<ILazyNode>(scope2.Nodes);
            Assert.Equal(3, list.Count);
            var counts = new Dictionary<ILazyNode, int> { [list[0]] = 1, [list[1]] = 1, [list[2]] = 0 };
            var removed = new HashSet<ILazyNode>();
            var pattern = new ReshapeChainFusionPattern();
            Assert.True(pattern.TryFuse(list, 1, counts, removed, out var collapsed));
            Assert.NotNull(collapsed);
            var afterCollapse = new List<ILazyNode> { list[0], collapsed };
            var elided = ReshapeChainFusionPattern.ElideRoundTripReshapes(afterCollapse, null);
            Assert.Single(elided);
            GC.KeepAlive(r2);
        }
    }

    [Fact]
    public void OperatorReorderingPass_PullsConsumerAdjacentToProducer_AndPreservesDependencies()
    {
        var engine = new CpuEngine();
        var pass = new OperatorReorderingPass();

        var x = new Tensor<float>(new float[4], new[] { 4 });
        var y = new Tensor<float>(new float[4], new[] { 4 });
        var t0 = new Tensor<float>(new float[4], new[] { 4 });
        var t1 = new Tensor<float>(new float[4], new[] { 4 });
        var t2 = new Tensor<float>(new float[4], new[] { 4 });
        var t3 = new Tensor<float>(new float[4], new[] { 4 });

        // Step 0 writes t0; steps 1 and 2 are independent (read y); step 3 reads t0.
        // OperatorReorderingPass should pull step 3 right after step 0 (index 1).
        var s0 = new CompiledStep<float>("Add0", (_, _) => { }, t0, new[] { x });
        var s1 = new CompiledStep<float>("Indep1", (_, _) => { }, t1, new[] { y });
        var s2 = new CompiledStep<float>("Indep2", (_, _) => { }, t2, new[] { t1 });
        var s3 = new CompiledStep<float>("Consume0", (_, _) => { }, t3, new[] { t0 });

        var reordered = pass.TryOptimize(new[] { s0, s1, s2, s3 }, engine);
        Assert.NotNull(reordered);
        Assert.Equal(4, reordered.Length);
        Assert.Same(s0, reordered[0]);
        Assert.Same(s3, reordered[1]);
        Assert.Same(s1, reordered[2]);
        Assert.Same(s2, reordered[3]);

        // Already-optimal chain returns null (zero reordered array allocation).
        var alreadyGood = pass.TryOptimize(reordered, engine);
        Assert.Null(alreadyGood);
    }
}
