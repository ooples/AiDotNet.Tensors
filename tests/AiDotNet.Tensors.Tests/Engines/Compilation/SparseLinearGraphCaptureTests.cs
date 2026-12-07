// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// A compiled inference plan containing a fused sparse linear (a weight that is mostly zero when the plan is traced)
/// must capture a CUDA graph like any other plan: the fused step stays on the device kernel through warmup, the
/// pre-residency pass and the capture, and never falls back to the host kernel (whose host read synchronizes the
/// stream, which a capturing stream rejects).
/// </summary>
[Collection("DirectGpuSerial")]
public class SparseLinearGraphCaptureTests
{
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public SparseLinearGraphCaptureTests(Xunit.Abstractions.ITestOutputHelper output) => _output = output;

    private const int Batch = 4, In = 16, Out = 12;

    private sealed class EngineScope : IDisposable
    {
        private readonly IEngine _prior = AiDotNetEngine.Current;
        public EngineScope(IEngine engine) => AiDotNetEngine.Current = engine;
        public void Dispose() => AiDotNetEngine.Current = _prior;
    }

    private static float[] Data(int n, int seed, float scale)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();
    }

    // [In, Out], about one weight in six non-zero (whole rows of zeros, like a structurally sparse init).
    private static float[] SparseWeight()
    {
        var w = new float[In * Out];
        var rng = new Random(3);
        for (int i = 0; i < In; i++)
        {
            if (i % 4 == 3) continue;
            for (int o = 0; o < Out; o++)
                if (rng.Next(5) == 0) w[i * Out + o] = (float)(rng.NextDouble() - 0.5);
        }
        return w;
    }

    private static float[] Reference(float[] x, float[] w, float[] b)
    {
        var y = new float[Batch * Out];
        for (int r = 0; r < Batch; r++)
            for (int o = 0; o < Out; o++)
            {
                double s = b[o];
                for (int i = 0; i < In; i++) s += (double)x[r * In + i] * w[i * Out + o];
                y[r * Out + o] = (float)(s / (1 + Math.Exp(-s))); // Swish
            }
        return y;
    }

    // zeroWeight: the traced weight is all zeros (a zero-initialized projection), so the CSR has no non-zeros and an
    // empty values tensor. withBias: the zero-bias device buffer path when false. producedInput: the fused step reads the device output
    // of an earlier step. residentWeight: the weight was computed on the device before tracing (its current values
    // live in a device buffer, as a freshly initialized parameter's do).
    [SkippableTheory]
    [InlineData(false, true, false, false)]
    [InlineData(false, false, false, false)]
    [InlineData(false, true, true, false)]
    [InlineData(false, true, false, true)]
    [InlineData(false, false, true, true)]
    [InlineData(true, true, false, false)]
    [InlineData(true, false, true, false)]
    [InlineData(true, true, true, true)]
    public void A_plan_with_a_fused_sparse_linear_captures_a_cuda_graph_and_matches_the_reference(
        bool zeroWeight, bool withBias, bool producedInput, bool residentWeight)
    {
        DirectGpuTensorEngine? gpu = null;
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is PlatformNotSupportedException or DllNotFoundException) { }
        Skip.If(gpu is null || !gpu.IsGpuAvailable, "GPU backend did not resolve.");
        using (gpu)
        {
            Skip.IfNot(gpu.GetBackend() is CudaBackend, "CUDA graph capture needs the CUDA backend.");
            Assert.IsType<DirectGpuTensorEngine>(gpu);
            Assert.IsType<CudaBackend>(gpu.GetBackend());

            var prior = CompiledInferencePlan<float>.InferenceCudaGraphOverride;
            CompiledInferencePlan<float>.InferenceCudaGraphOverride = true;
            try
            {
                var w = zeroWeight ? new float[In * Out] : SparseWeight();
                var bData = Data(Out, 7, 0.1f);
                if (!withBias) bData = new float[Out];
                var weight = new Tensor<float>((float[])w.Clone(), new[] { In, Out });
                if (residentWeight)
                {
                    using (new EngineScope(gpu))
                        weight = gpu.TensorMultiplyScalar(weight, 1f);
                }
                var bias = new Tensor<float>(bData, new[] { Out });
                var x = new Tensor<float>(new[] { Batch, In });

                CompiledInferencePlan<float> plan;
                using (new EngineScope(gpu))
                using (var scope = GraphMode.EnableInference())
                {
                    var h = producedInput ? gpu.TensorMultiplyScalar(x, 0.5f) : x;
                    var mm = gpu.TensorMatMul(h, weight);
                    var y = gpu.Swish(withBias ? gpu.TensorAdd(mm, bias) : mm);
                    plan = scope.CompileInference(y, new[] { x }, Array.Empty<(Tensor<float>, Tensor<float>)>());
                }
                using (plan)
                {
                    Assert.Contains("FusedSparseLinear", StepNames(plan));
                    GpuLaunchProbe.Reset();
                    long replayReadbacks = 0;
                    for (int call = 0; call < 6; call++)
                    {
                        var xs = Data(Batch * In, 100 + call, 1f);
                        plan.SetInputs(new[] { new Tensor<float>(xs, new[] { Batch, In }) });
                        long readbacksBefore = GpuLaunchProbe.Readbacks;
                        var result = plan.Execute();
                        // Device-to-host reads inside the plan itself (the caller's ToArray below is not counted).
                        long planReadbacks = GpuLaunchProbe.Readbacks - readbacksBefore;
                        _output.WriteLine($"call {call}: plan readbacks {planReadbacks}");
                        if (call >= 2) replayReadbacks += planReadbacks;
                        var got = result.ToArray();
                        var want = Reference(producedInput ? xs.Select(v => v * 0.5f).ToArray() : xs, w, bData);
                        for (int i = 0; i < want.Length; i++)
                            Assert.True(Math.Abs(got[i] - want[i]) < 1e-4f, $"call {call} [{i}]: {got[i]} vs {want[i]}");
                    }

                    var exec = typeof(CompiledInferencePlan<float>).GetField("_graphExec", BindingFlags.NonPublic | BindingFlags.Instance);
                    Assert.NotNull(exec);
                    Assert.True(exec?.GetValue(plan) is IntPtr h && h != IntPtr.Zero, "the plan is not replaying a captured graph");
                    Assert.DoesNotContain(GpuLaunchProbe.Fallbacks, f => f.Contains("FusedSparseLinear"));
                    Assert.Equal(0, replayReadbacks); // a replayed call reads nothing back to the host
                }
            }
            finally { CompiledInferencePlan<float>.InferenceCudaGraphOverride = prior; }
        }
    }

    // A weight rewritten dense after compile (a checkpoint loaded into the traced weight) switches the step to its
    // dense GEMM. On the GPU engine that GEMM runs on the device: the host GEMM read the device-produced input back,
    // so the plan never captured and every call synchronized.
    [SkippableFact]
    public void A_weight_rewritten_dense_after_compile_keeps_the_step_on_the_device()
    {
        DirectGpuTensorEngine? gpu = null;
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is PlatformNotSupportedException or DllNotFoundException) { }
        Skip.If(gpu is null || !gpu.IsGpuAvailable, "GPU backend did not resolve.");
        using (gpu)
        {
            Skip.IfNot(gpu.GetBackend() is CudaBackend, "CUDA graph capture needs the CUDA backend.");
            Assert.IsType<DirectGpuTensorEngine>(gpu);
            var prior = CompiledInferencePlan<float>.InferenceCudaGraphOverride;
            CompiledInferencePlan<float>.InferenceCudaGraphOverride = true;
            try
            {
                var w = SparseWeight();
                var bData = Data(Out, 7, 0.1f);
                var weight = new Tensor<float>((float[])w.Clone(), new[] { In, Out });
                var bias = new Tensor<float>(bData, new[] { Out });
                var x = new Tensor<float>(new[] { Batch, In });
                CompiledInferencePlan<float> plan;
                using (new EngineScope(gpu))
                using (var scope = GraphMode.EnableInference())
                {
                    var mm = gpu.TensorMatMul(gpu.TensorMultiplyScalar(x, 0.5f), weight);
                    plan = scope.CompileInference(gpu.Swish(gpu.TensorAdd(mm, bias)), new[] { x }, Array.Empty<(Tensor<float>, Tensor<float>)>());
                }
                using (plan)
                {
                    Assert.Contains("FusedSparseLinear", StepNames(plan));
                    var dense = Data(In * Out, 11, 0.5f); // every entry non-zero: no longer sparse
                    GpuLaunchProbe.Reset();
                    long replayReadbacks = 0;
                    for (int call = 0; call < 6; call++)
                    {
                        if (call == 0)
                        {
                            weight.CopyFromArray(dense);
                            w = dense;
                        }
                        var xs = Data(Batch * In, 200 + call, 1f);
                        plan.SetInputs(new[] { new Tensor<float>(xs, new[] { Batch, In }) });
                        long readbacksBefore = GpuLaunchProbe.Readbacks;
                        var result = plan.Execute();
                        // Device-to-host reads inside the plan itself (the caller's ToArray below is not counted).
                        long planReadbacks = GpuLaunchProbe.Readbacks - readbacksBefore;
                        var got = result.ToArray();
                        _output.WriteLine($"call {call}: plan readbacks {planReadbacks}");
                        if (call >= 2) replayReadbacks += planReadbacks;
                        var want = Reference(xs.Select(v => v * 0.5f).ToArray(), w, bData);
                        for (int i = 0; i < want.Length; i++)
                            Assert.True(Math.Abs(got[i] - want[i]) < 1e-4f, $"call {call} [{i}]: {got[i]} vs {want[i]}");
                    }

                    Assert.DoesNotContain(GpuLaunchProbe.Fallbacks, f => f.Contains("FusedDenseLinear") || f.Contains("FusedSparseLinear"));
                    var exec = typeof(CompiledInferencePlan<float>).GetField("_graphExec", BindingFlags.NonPublic | BindingFlags.Instance);
                    Assert.True(exec?.GetValue(plan) is IntPtr h && h != IntPtr.Zero, "the plan is not replaying a captured graph");
                    Assert.Equal(0, replayReadbacks);
                }
            }
            finally { CompiledInferencePlan<float>.InferenceCudaGraphOverride = prior; }
        }
    }

    // A weight rewritten after the plan captured its graph (a checkpoint loaded mid-serving, a sparse weight made dense):
    // the graph froze the old weight's buffer and the step's kernel choice, so a replay would keep serving the old
    // weight. The plan drops the graph, runs that call eagerly and captures the steps as they now run.
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_weight_rewritten_after_capture_is_not_replayed_stale(bool sparseAtTrace)
    {
        DirectGpuTensorEngine? gpu = null;
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is PlatformNotSupportedException or DllNotFoundException) { }
        Skip.If(gpu is null || !gpu.IsGpuAvailable, "GPU backend did not resolve.");
        using (gpu)
        {
            Skip.IfNot(gpu.GetBackend() is CudaBackend, "CUDA graph capture needs the CUDA backend.");
            Assert.IsType<DirectGpuTensorEngine>(gpu);
            var prior = CompiledInferencePlan<float>.InferenceCudaGraphOverride;
            CompiledInferencePlan<float>.InferenceCudaGraphOverride = true;
            try
            {
                var w = sparseAtTrace ? SparseWeight() : Data(In * Out, 5, 0.5f);
                var bData = Data(Out, 7, 0.1f);
                var weight = new Tensor<float>((float[])w.Clone(), new[] { In, Out });
                var bias = new Tensor<float>(bData, new[] { Out });
                var x = new Tensor<float>(new[] { Batch, In });
                CompiledInferencePlan<float> plan;
                using (new EngineScope(gpu))
                using (var scope = GraphMode.EnableInference())
                {
                    var mm = gpu.TensorMatMul(gpu.TensorMultiplyScalar(x, 0.5f), weight);
                    plan = scope.CompileInference(gpu.Swish(gpu.TensorAdd(mm, bias)), new[] { x }, Array.Empty<(Tensor<float>, Tensor<float>)>());
                }
                using (plan)
                {
                    var exec = typeof(CompiledInferencePlan<float>).GetField("_graphExec", BindingFlags.NonPublic | BindingFlags.Instance)!;
                    bool Replaying() => exec.GetValue(plan) is IntPtr h && h != IntPtr.Zero;
                    const int rewriteAt = 5, calls = 10;
                    for (int call = 0; call < calls; call++)
                    {
                        if (call == rewriteAt)
                        {
                            Assert.True(Replaying(), "the plan should be replaying a captured graph before the rewrite");
                            w = Data(In * Out, 11, 0.5f);
                            weight.CopyFromArray(w);
                        }
                        var xs = Data(Batch * In, 300 + call, 1f);
                        plan.SetInputs(new[] { new Tensor<float>(xs, new[] { Batch, In }) });
                        var got = plan.Execute().ToArray();
                        var want = Reference(xs.Select(v => v * 0.5f).ToArray(), w, bData);
                        for (int i = 0; i < want.Length; i++)
                            Assert.True(Math.Abs(got[i] - want[i]) < 1e-4f, $"call {call} [{i}]: {got[i]} vs {want[i]}");
                    }

                    Assert.Equal(1, plan.LeafRewriteRecaptures);
                    Assert.True(Replaying(), "the plan should capture again after the rewrite");
                }
            }
            finally { CompiledInferencePlan<float>.InferenceCudaGraphOverride = prior; }
        }
    }

    // The engine entry point itself, eagerly: a CSR with no non-zeros (output = activation(bias)) runs the device
    // kernel instead of failing the empty values upload and falling back to the host kernel.
    [SkippableFact]
    public void An_empty_csr_runs_on_the_device()
    {
        DirectGpuTensorEngine? gpu = null;
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is PlatformNotSupportedException or DllNotFoundException) { }
        Skip.If(gpu is null || !gpu.IsGpuAvailable, "GPU backend did not resolve.");
        using (gpu)
        {
            Assert.IsType<DirectGpuTensorEngine>(gpu);
            Skip.IfNot(gpu.GetBackend() is IFusedAdvancedKernels, "The backend has no fused sparse-linear kernel.");
            var xs = Data(Batch * In, 1, 1f);
            var bData = Data(Out, 2, 0.5f);
            var x = new Tensor<float>(xs, new[] { Batch, In });
            var bias = new Tensor<float>(bData, new[] { Out });
            var values = new Tensor<float>(Array.Empty<float>(), new[] { 0 });
            GpuLaunchProbe.Reset();
            var y = gpu.FusedSparseLinear(x, new int[Out + 1], Array.Empty<int>(), values, bias, FusedActivationType.Swish)
                .ToArray();
            Assert.DoesNotContain(GpuLaunchProbe.Fallbacks, f => f.Contains("FusedSparseLinear"));
            var want = Reference(xs, new float[In * Out], bData);
            for (int i = 0; i < want.Length; i++)
                Assert.True(Math.Abs(y[i] - want[i]) < 1e-5f, $"[{i}]: {y[i]} vs {want[i]}");
        }
    }

    private static string[] StepNames(CompiledInferencePlan<float> plan)
    {
        const BindingFlags all = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;
        var steps = typeof(CompiledInferencePlan<float>).GetField("_steps", all)?.GetValue(plan) as Array;
        return steps?.Cast<object>().Select(s => s.GetType().GetField("OpName", all)?.GetValue(s) as string ?? "").ToArray()
            ?? Array.Empty<string>();
    }
}
