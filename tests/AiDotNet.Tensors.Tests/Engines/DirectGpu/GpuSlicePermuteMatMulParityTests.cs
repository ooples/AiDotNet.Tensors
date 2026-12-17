// Copyright (c) CrowdTrainer LLC. All rights reserved.

using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Parity and zero-readback residency tests for <see cref="DirectGpuTensorEngine"/>
/// <c>TensorSliceAxis</c> (including tape backward <c>TensorSetSliceAxis</c>),
/// offset/permuted strided views, non-contiguous 4D <c>TensorMatMul</c>, and
/// broadcast multiply/divide backward routing.
/// </summary>
[Collection("VulkanGlobalState")]
public sealed class GpuSlicePermuteMatMulParityTests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;

    public GpuSlicePermuteMatMulParityTests(DirectGpuTensorEngineTestFixture fixture) => _fixture = fixture;

    private IEngine RequireGpu()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        return _fixture.Engine ?? throw new InvalidOperationException("GPU fixture reported available without an engine.");
    }

    private static Tensor<float> RandomTensor(int[] shape, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<float>(shape);
        for (int i = 0; i < t.Length; i++)
            t[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return t;
    }

    private static void AssertClose(float[] expected, float[] actual, float tol, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tol,
                $"{label}[{i}]: expected {expected[i]}, actual {actual[i]} (diff={Math.Abs(expected[i] - actual[i])}, tol={tol})");
        }
    }

    [SkippableTheory]
    [InlineData(0, 1)]
    [InlineData(1, 2)]
    [InlineData(2, 3)]
    public void TensorSliceAxis_UnderTape_StaysOnDevice_AndMatchesCpuBackward(int axis, int index)
    {
        IEngine gpu = RequireGpu();
        IEngine cpu = new CpuEngine();
        var previous = AiDotNetEngine.Current;
        bool savedCapture = GpuLaunchProbe.CaptureReadbackSites;
        try
        {
            var x = RandomTensor(new[] { 3, 4, 5 }, seed: 101 + axis);

            float[] RunCpu(out float[] grad)
            {
                AiDotNetEngine.Current = cpu;
                using var tape = new GradientTape<float>();
                var h = cpu.TensorTanh(x);
                var s = cpu.TensorSliceAxis(h, axis, index);
                var w = RandomTensor(s.Shape.ToArray(), seed: 202 + axis);
                var loss = cpu.ReduceSum(cpu.TensorMultiply(s, w), null, keepDims: false);
                grad = tape.ComputeGradients(loss, new[] { x })[x].ToArray();
                return s.ToArray();
            }

            var expectedOut = RunCpu(out var expectedGrad);

            AiDotNetEngine.Current = gpu;
            GpuLaunchProbe.CaptureReadbackSites = true;
            long fwdReadback;
            long bwdReadback;
            string fwdSites;
            string bwdSites;
            Tensor<float> gpuSlice;
            Tensor<float> gpuGrad;
            using (var tape = new GradientTape<float>())
            {
                var h = gpu.TensorTanh(x);
                GpuLaunchProbe.Reset();
                gpuSlice = gpu.TensorSliceAxis(h, axis, index);
                fwdReadback = GpuLaunchProbe.ReadbackBytes;
                fwdSites = string.Join("; ", GpuLaunchProbe.ReadbackSites);

                var w = RandomTensor(gpuSlice.Shape.ToArray(), seed: 202 + axis);
                var loss = gpu.ReduceSum(gpu.TensorMultiply(gpuSlice, w), null, keepDims: false);
                GpuLaunchProbe.Reset();
                gpuGrad = tape.ComputeGradients(loss, new[] { x })[x];
                bwdReadback = GpuLaunchProbe.ReadbackBytes;
                bwdSites = string.Join("; ", GpuLaunchProbe.ReadbackSites);
            }

            Assert.True(fwdReadback == 0, $"TensorSliceAxis forward (axis={axis}) read back {fwdReadback} bytes: {fwdSites}");
            Assert.True(bwdReadback <= 64, $"TensorSliceAxis backward (axis={axis}) read back {bwdReadback} bytes: {bwdSites}");
            AssertClose(expectedOut, gpuSlice.ToArray(), 1e-5f, $"slice_axis={axis}_fwd");
            AssertClose(expectedGrad, gpuGrad.ToArray(), 1e-4f, $"slice_axis={axis}_bwd");
        }
        finally
        {
            GpuLaunchProbe.CaptureReadbackSites = savedCapture;
            AiDotNetEngine.Current = previous;
        }
    }

    [SkippableFact]
    public void TensorSliceAxis_NonContiguousPermutedInput_StaysOnDevice_AndMatchesCpu()
    {
        IEngine gpu = RequireGpu();
        IEngine cpu = new CpuEngine();
        var previous = AiDotNetEngine.Current;
        bool savedCapture = GpuLaunchProbe.CaptureReadbackSites;
        try
        {
            var x = RandomTensor(new[] { 2, 5, 3, 4 }, seed: 303);

            AiDotNetEngine.Current = cpu;
            float[] expectedOut;
            float[] expectedGrad;
            using (var tape = new GradientTape<float>())
            {
                var p = cpu.TensorPermute(cpu.TensorTanh(x), new[] { 0, 2, 1, 3 });
                var s = cpu.TensorSliceAxis(p, 2, 3);
                var w = RandomTensor(s.Shape.ToArray(), seed: 304);
                var loss = cpu.ReduceSum(cpu.TensorMultiply(s, w), null, keepDims: false);
                expectedGrad = tape.ComputeGradients(loss, new[] { x })[x].ToArray();
                expectedOut = s.ToArray();
            }

            AiDotNetEngine.Current = gpu;
            GpuLaunchProbe.CaptureReadbackSites = true;
            long fwdReadback;
            string fwdSites;
            Tensor<float> gpuSlice;
            Tensor<float> gpuGrad;
            using (var tape = new GradientTape<float>())
            {
                var p = gpu.TensorPermute(gpu.TensorTanh(x), new[] { 0, 2, 1, 3 });
                Assert.False(p.IsContiguous);
                GpuLaunchProbe.Reset();
                gpuSlice = gpu.TensorSliceAxis(p, 2, 3);
                fwdReadback = GpuLaunchProbe.ReadbackBytes;
                fwdSites = string.Join("; ", GpuLaunchProbe.ReadbackSites);

                var w = RandomTensor(gpuSlice.Shape.ToArray(), seed: 304);
                var loss = gpu.ReduceSum(gpu.TensorMultiply(gpuSlice, w), null, keepDims: false);
                gpuGrad = tape.ComputeGradients(loss, new[] { x })[x];
            }

            Assert.True(fwdReadback == 0, $"Non-contiguous TensorSliceAxis read back {fwdReadback} bytes: {fwdSites}");
            AssertClose(expectedOut, gpuSlice.ToArray(), 1e-5f, "noncontig_slice_fwd");
            AssertClose(expectedGrad, gpuGrad.ToArray(), 1e-4f, "noncontig_slice_bwd");
        }
        finally
        {
            GpuLaunchProbe.CaptureReadbackSites = savedCapture;
            AiDotNetEngine.Current = previous;
        }
    }

    [SkippableFact]
    public void OffsetSlicedPermutedView_StaysOnDevice_AndMatchesCpu()
    {
        IEngine gpu = RequireGpu();
        IEngine cpu = new CpuEngine();
        var previous = AiDotNetEngine.Current;
        bool savedCapture = GpuLaunchProbe.CaptureReadbackSites;
        try
        {
            var x = RandomTensor(new[] { 3, 2, 4, 5 }, seed: 404);
            AiDotNetEngine.Current = cpu;
            var expectedPerm = cpu.TensorPermute(cpu.TensorNarrow(cpu.TensorTanh(x), 0, 1, 2), new[] { 0, 1, 3, 2 });
            var expectedScaled = cpu.TensorMultiplyScalar(expectedPerm, 1.5f).ToArray();
            var expectedContig = expectedPerm.Contiguous().ToArray();

            AiDotNetEngine.Current = gpu;
            var resident = gpu.TensorTanh(x);
            GpuLaunchProbe.CaptureReadbackSites = true;
            GpuLaunchProbe.Reset();
            var narrowed = gpu.TensorNarrow(resident, 0, 1, 2);
            var permuted = gpu.TensorPermute(narrowed, new[] { 0, 1, 3, 2 });
            Assert.False(permuted.IsContiguous);
            Assert.Equal(0, GpuLaunchProbe.Count);

            var scaled = gpu.TensorMultiplyScalar(permuted, 1.5f);
            var contig = permuted.Contiguous();
            long readback = GpuLaunchProbe.ReadbackBytes;
            string sites = string.Join("; ", GpuLaunchProbe.ReadbackSites);

            Assert.True(readback == 0, $"Offset-sliced permuted view read back {readback} bytes: {sites}");
            AssertClose(expectedScaled, scaled.ToArray(), 1e-5f, "offset_perm_scaled");
            AssertClose(expectedContig, contig.ToArray(), 1e-5f, "offset_perm_contig");
        }
        finally
        {
            GpuLaunchProbe.CaptureReadbackSites = savedCapture;
            AiDotNetEngine.Current = previous;
        }
    }

    [SkippableFact]
    public void NonContiguous4DTensorMatMul_AndOffsetSliced4D_StayOnDevice_AndMatchCpuBackward()
    {
        IEngine gpu = RequireGpu();
        IEngine cpu = new CpuEngine();
        var previous = AiDotNetEngine.Current;
        bool savedCapture = GpuLaunchProbe.CaptureReadbackSites;
        try
        {
            // Packed [2, 2, 5, 3, 4] -> narrow along axis 0 at index 0 and 1 to get nonzero storage offset for K.
            var packed = RandomTensor(new[] { 4, 5, 3, 4 }, seed: 501);
            var weights = RandomTensor(new[] { 2, 3, 5, 5 }, seed: 503);

            AiDotNetEngine.Current = cpu;
            float[] expectedOut;
            float[] expectedGrad;
            using (var tape = new GradientTape<float>())
            {
                var h = cpu.TensorTanh(packed);
                var q = cpu.TensorPermute(cpu.TensorNarrow(h, 0, 0, 2), new[] { 0, 2, 1, 3 });
                var kT = cpu.TensorPermute(cpu.TensorNarrow(h, 0, 2, 2), new[] { 0, 2, 3, 1 });
                var scores = cpu.TensorMatMul(q, kT);
                var loss = cpu.ReduceSum(cpu.TensorMultiply(scores, weights), null, keepDims: false);
                expectedGrad = tape.ComputeGradients(loss, new[] { packed })[packed].ToArray();
                expectedOut = scores.ToArray();
            }

            AiDotNetEngine.Current = gpu;
            GpuLaunchProbe.CaptureReadbackSites = true;
            long fwdReadback;
            long bwdReadback;
            string fwdSites;
            string bwdSites;
            Tensor<float> gpuScores;
            Tensor<float> gpuGrad;
            using (var tape = new GradientTape<float>())
            {
                var h = gpu.TensorTanh(packed);
                var q = gpu.TensorPermute(gpu.TensorNarrow(h, 0, 0, 2), new[] { 0, 2, 1, 3 });
                var kT = gpu.TensorPermute(gpu.TensorNarrow(h, 0, 2, 2), new[] { 0, 2, 3, 1 });
                Assert.False(q.IsContiguous);
                Assert.False(kT.IsContiguous);
                GpuLaunchProbe.Reset();
                gpuScores = gpu.TensorMatMul(q, kT);
                fwdReadback = GpuLaunchProbe.ReadbackBytes;
                fwdSites = string.Join("; ", GpuLaunchProbe.ReadbackSites);

                var loss = gpu.ReduceSum(gpu.TensorMultiply(gpuScores, weights), null, keepDims: false);
                GpuLaunchProbe.Reset();
                gpuGrad = tape.ComputeGradients(loss, new[] { packed })[packed];
                bwdReadback = GpuLaunchProbe.ReadbackBytes;
                bwdSites = string.Join("; ", GpuLaunchProbe.ReadbackSites);
            }

            Assert.True(fwdReadback == 0, $"Non-contiguous offset 4D TensorMatMul forward read back {fwdReadback} bytes: {fwdSites}");
            Assert.True(bwdReadback <= 64, $"Non-contiguous offset 4D TensorMatMul backward read back {bwdReadback} bytes: {bwdSites}");
            AssertClose(expectedOut, gpuScores.ToArray(), 1e-4f, "nc4d_offset_mm_fwd");
            AssertClose(expectedGrad, gpuGrad.ToArray(), 1e-4f, "nc4d_offset_mm_grad");
        }
        finally
        {
            GpuLaunchProbe.CaptureReadbackSites = savedCapture;
            AiDotNetEngine.Current = previous;
        }
    }

    [SkippableFact]
    public void BroadcastMultiplyAndDivideBackward_StayOnDevice_UnderStrictShapePolicy()
    {
        CpuEngine gpu = (CpuEngine)RequireGpu();
        CpuEngine cpu = new CpuEngine();
        var previous = AiDotNetEngine.Current;
        bool savedCapture = GpuLaunchProbe.CaptureReadbackSites;
        try
        {
            var a = RandomTensor(new[] { 2, 4, 6 }, seed: 701);
            var bRaw = RandomTensor(new[] { 1, 4, 1 }, seed: 702);
            var b = new Tensor<float>(new[] { 1, 4, 1 });
            for (int i = 0; i < b.Length; i++) b[i] = bRaw[i] + 2.5f; // keep away from zero for divide
            var w = RandomTensor(new[] { 2, 4, 6 }, seed: 703);

            void Run(CpuEngine e, out float[] mulGa, out float[] mulGb, out float[] divGa, out float[] divGb, out long readback, out string sites)
            {
                AiDotNetEngine.Current = e;
                using var strict = ShapePolicy.Strict();
                using (var tape = new GradientTape<float>())
                {
                    var y = e.TensorBroadcastMultiply(e.TensorTanh(a), e.TensorTanh(b));
                    var loss = e.ReduceSum(e.TensorMultiply(y, w), null, keepDims: false);
                    GpuLaunchProbe.Reset();
                    var g = tape.ComputeGradients(loss, new[] { a, b });
                    readback = GpuLaunchProbe.ReadbackBytes;
                    sites = string.Join("; ", GpuLaunchProbe.ReadbackSites);
                    mulGa = g[a].ToArray();
                    mulGb = g[b].ToArray();
                }
                using (var tape = new GradientTape<float>())
                {
                    var y = e.TensorBroadcastDivide(e.TensorTanh(a), b);
                    var loss = e.ReduceSum(e.TensorMultiply(y, w), null, keepDims: false);
                    GpuLaunchProbe.Reset();
                    var g = tape.ComputeGradients(loss, new[] { a, b });
                    readback += GpuLaunchProbe.ReadbackBytes;
                    var divSites = string.Join("; ", GpuLaunchProbe.ReadbackSites);
                    if (divSites.Length > 0)
                        sites = divSites;
                    divGa = g[a].ToArray();
                    divGb = g[b].ToArray();
                }
            }

            Run(cpu, out var cpuMulGa, out var cpuMulGb, out var cpuDivGa, out var cpuDivGb, out _, out _);
            GpuLaunchProbe.CaptureReadbackSites = true;
            Run(gpu, out var gpuMulGa, out var gpuMulGb, out var gpuDivGa, out var gpuDivGb, out var bwdReadback, out var bwdSites);

            Assert.True(bwdReadback <= 128, $"Broadcast mul/div backward read back {bwdReadback} bytes: {bwdSites}");
            AssertClose(cpuMulGa, gpuMulGa, 1e-4f, "bmul_ga");
            AssertClose(cpuMulGb, gpuMulGb, 1e-4f, "bmul_gb");
            AssertClose(cpuDivGa, gpuDivGa, 1e-4f, "bdiv_ga");
            AssertClose(cpuDivGb, gpuDivGb, 1e-4f, "bdiv_gb");
        }
        finally
        {
            GpuLaunchProbe.CaptureReadbackSites = savedCapture;
            AiDotNetEngine.Current = previous;
        }
    }
}
