// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Tests that verify GPU results match CPU reference implementation.
// Goal: Find precision bugs and numerical inconsistencies between GPU and CPU.

using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.TestHelpers;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Tests comparing GPU backend results against CPU reference implementations.
/// These tests are designed to catch:
/// - Precision differences between GPU and CPU floating point
/// - Shader implementation bugs
/// - Data transfer corruption
/// - Memory layout mismatches
/// </summary>
[Collection("VulkanGlobalState")]
public class GpuCpuConsistencyTests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _directGpuFixture;
    private readonly bool _isVulkanAvailable;
    private readonly VulkanBackend? _backend;
    private readonly bool _isDirectGpuAvailable;
    private const float Tolerance = 1e-5f;
    private const float RelativeTolerance = 1e-4f;
    // Calls to ops that DirectGpuTensorEngine overrides only as explicit IEngine implementations go through
    // ((IEngine)gpu): on the concrete type they bind to the inherited CpuEngine method and compare the CPU with itself.
    private DirectGpuTensorEngine Gpu => _directGpuFixture.Engine ?? throw new InvalidOperationException(
        "Direct GPU engine was not initialized.", _directGpuFixture.InitializationException);

    public GpuCpuConsistencyTests(DirectGpuTensorEngineTestFixture directGpuFixture)
    {
        _directGpuFixture = directGpuFixture;
        try
        {
            _backend = VulkanBackend.Instance;
            _isVulkanAvailable = _backend.Initialize();
        }
        catch
        {
            _isVulkanAvailable = false;
        }

        // DirectGpu availability is probed once per class by the fixture. A real initialization
        // regression still escapes fixture construction; only absent platform/runtime cases skip.
        _isDirectGpuAvailable = directGpuFixture.IsAvailable;
    }

    /// <summary>
    /// Skips the test if Vulkan is not available. Use for tests that call VulkanBackend directly.
    /// </summary>
    private void SkipIfNoGpu()
    {
        Skip.If(!_isVulkanAvailable, "Vulkan GPU backend not available on this system");
    }

    /// <summary>
    /// Skips the test if no DirectGpu backend (CUDA, OpenCL, or HIP) is available.
    /// Use for tests that use DirectGpuTensorEngine.
    /// </summary>
    private void SkipIfNoDirectGpu()
    {
        Skip.If(!_isDirectGpuAvailable, "No DirectGpu backend (CUDA/OpenCL/HIP) available on this system");
    }

    private static bool AreClose(float expected, float actual, float tolerance = Tolerance)
    {
        if (float.IsNaN(expected) && float.IsNaN(actual)) return true;
        if (float.IsInfinity(expected) && float.IsInfinity(actual))
            return Math.Sign(expected) == Math.Sign(actual);
        return Math.Abs(expected - actual) <= tolerance;
    }

    private static bool IsSubnormal(float value)
    {
        // A subnormal (denormalized) float has exponent bits all zero but non-zero mantissa
        return value != 0.0f && MathF.Abs(value) < 1.175494351e-38f; // smallest positive normal float
    }

    private static bool AreCloseRelative(float expected, float actual, float relativeTolerance = RelativeTolerance)
    {
        if (float.IsNaN(expected) && float.IsNaN(actual)) return true;
        if (float.IsInfinity(expected) && float.IsInfinity(actual))
            return Math.Sign(expected) == Math.Sign(actual);
        if (Math.Abs(expected) < Tolerance) return Math.Abs(actual) < Tolerance;
        return Math.Abs((expected - actual) / expected) <= relativeTolerance;
    }

    private static float DeterministicValue(int value)
    {
        unchecked
        {
            uint x = (uint)value * 747_796_405u + 2_891_336_453u;
            x = ((x >> (int)((x >> 28) + 4)) ^ x) * 277_803_737u;
            x = (x >> 22) ^ x;
            return (x & 0xFFFF) / 65_535f - 0.5f;
        }
    }

    private static int[] ExpectedBroadcastShape(int[] left, int[] right)
    {
        int rank = Math.Max(left.Length, right.Length);
        var result = new int[rank];
        for (int axis = 0; axis < rank; axis++)
        {
            int leftAxis = axis - (rank - left.Length);
            int rightAxis = axis - (rank - right.Length);
            int leftDim = leftAxis < 0 ? 1 : left[leftAxis];
            int rightDim = rightAxis < 0 ? 1 : right[rightAxis];
            Assert.True(leftDim == rightDim || leftDim == 1 || rightDim == 1,
                $"Test operands are not broadcast-compatible at axis {axis}: {leftDim} vs {rightDim}.");
            result[axis] = leftDim == 1 ? rightDim : leftDim;
        }
        return result;
    }

    [SkippableTheory]
    [InlineData(FusedActivationType.ReLU6)]
    [InlineData(FusedActivationType.ReLU)]
    public void IEngineBatchNormInference_WithActivation_MatchesCpu(FusedActivationType activation)
    {
        SkipIfNoDirectGpu();
        const int n = 3, c = 5, hw = 7;
        var rng = new Random(11);
        float[] R(int len, float scale, float shift) => Enumerable.Range(0, len).Select(_ => (float)(rng.NextDouble() * scale + shift)).ToArray();
        var x = R(n * c * hw * hw, 16f, -8f);
        var gamma = R(c, 2f, 0.5f); var beta = R(c, 4f, -2f); var mean = R(c, 2f, -1f); var variance = R(c, 1f, 0.1f);
        Tensor<float> T(float[] d, params int[] s) => new Tensor<float>((float[])d.Clone(), s);
        var cpu = new CpuEngine();
        var expected = cpu.BatchNormInference(T(x, n, c, hw, hw), T(gamma, c), T(beta, c), T(mean, c), T(variance, c), 1e-5, activation);
        var actual = ((IEngine)Gpu).BatchNormInference(T(x, n, c, hw, hw), T(gamma, c), T(beta, c), T(mean, c), T(variance, c), 1e-5, activation);
        var e = expected.ToArray(); var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++) Assert.True(Math.Abs(e[i] - a[i]) <= 1e-4f + 1e-4f * Math.Abs(e[i]), $"[{i}] {e[i]} vs {a[i]}");
    }

    [SkippableTheory]
    [InlineData(16, 32, 64, 1, 31)]   // a GRU's last timestep: one strided gather, float4-aligned rows
    [InlineData(5, 7, 3, 1, 6)]       // rows off the float4 grid
    [InlineData(3, 4, 5, 0, 2)]       // leading axis: a single contiguous run
    [InlineData(2, 3, 4, 2, 1)]       // innermost axis: unit-length rows
    public void IEngineTensorSliceAxis_StridedGather_MatchesCpu(int d0, int d1, int d2, int axis, int index)
    {
        SkipIfNoDirectGpu();
        var data = new float[d0 * d1 * d2];
        for (int i = 0; i < data.Length; i++) data[i] = i * 0.25f - 3f;
        var cpu = new CpuEngine();
        var expected = cpu.TensorSliceAxis(new Tensor<float>((float[])data.Clone(), [d0, d1, d2]), axis, index);
        var actual = ((IEngine)Gpu).TensorSliceAxis(new Tensor<float>((float[])data.Clone(), [d0, d1, d2]), axis, index);
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        Assert.Equal(expected.ToArray(), actual.ToArray());
    }

    [SkippableFact]
    public void VectorReductions_OfDouble_UseTheCpuEngine_AndOfFloat_MatchIt()
    {
        // Sum and Mean cast every Vector<T> to Vector<float> for the kernel; for double that threw
        // InvalidCastException out of the engine (AiDotNet DecisionTreeRegression feature importances), and
        // DotProduct threw and swallowed it on every call.
        SkipIfNoDirectGpu();
        var gpu = (IEngine)Gpu;
        var cpu = new CpuEngine();
        var a = new Vector<double>([0.1, 2.5, -3.75, 1e-3, 7.0]);
        var b = new Vector<double>([1.5, -0.5, 2.0, 4.0, 0.25]);

        Assert.Equal(cpu.Sum(a), gpu.Sum(a));
        Assert.Equal(cpu.Mean(a), gpu.Mean(a));
        Assert.Equal(cpu.DotProduct(a, b), gpu.DotProduct(a, b));

        var af = new Vector<float>([0.1f, 2.5f, -3.75f, 1e-3f, 7.0f]);
        var bf = new Vector<float>([1.5f, -0.5f, 2.0f, 4.0f, 0.25f]);
        Assert.Equal(cpu.Sum(af), gpu.Sum(af), 4);
        Assert.Equal(cpu.Mean(af), gpu.Mean(af), 4);
        Assert.Equal(cpu.DotProduct(af, bf), gpu.DotProduct(af, bf), 4);
    }

    [SkippableFact]
    public void VectorReductions_OfNullFloatOperands_FailAsTheCpuEngineDoes()
    {
        // The float GPU branch dereferenced its operands before any validation; a null one must fail as the CPU
        // engine's does, not surface as a NullReferenceException from the upload.
        SkipIfNoDirectGpu();
        var gpu = (IEngine)Gpu;
        var cpu = (IEngine)new CpuEngine();
        var v = new Vector<float>([1f, 2f, 3f]);
        Vector<float>? missing = null;

        Assert.Throws<ArgumentNullException>(() => cpu.Sum(missing));
        Assert.Throws<ArgumentNullException>(() => gpu.Sum(missing));
        Assert.Throws<ArgumentNullException>(() => cpu.Mean(missing));
        Assert.Throws<ArgumentNullException>(() => gpu.Mean(missing));
        Assert.Throws<ArgumentNullException>(() => cpu.DotProduct(missing, v));
        Assert.Throws<ArgumentNullException>(() => gpu.DotProduct(missing, v));
        Assert.Throws<ArgumentNullException>(() => cpu.DotProduct(v, missing));
        Assert.Throws<ArgumentNullException>(() => gpu.DotProduct(v, missing));
    }

    [SkippableFact]
    public void VectorReductions_OfEmptyOrMismatchedFloatOperands_AnswerAsTheCpuEngineDoes()
    {
        // No backend allocates a zero-length buffer, and the dot kernel reads a.Length elements of both operands.
        SkipIfNoDirectGpu();
        var gpu = (IEngine)Gpu;
        var cpu = (IEngine)new CpuEngine();
        var empty = new Vector<float>(0);
        var three = new Vector<float>([1f, 2f, 3f]);
        var five = new Vector<float>([1f, 2f, 3f, 4f, 5f]);

        Assert.Equal(cpu.Sum(empty), gpu.Sum(empty));
        Assert.Equal(cpu.DotProduct(empty, empty), gpu.DotProduct(empty, empty));
        Assert.Equal(Assert.Throws<ArgumentException>(() => cpu.Mean(empty)).Message,
            Assert.Throws<ArgumentException>(() => gpu.Mean(empty)).Message);
        Assert.Equal(Assert.Throws<ArgumentException>(() => cpu.DotProduct(five, three)).Message,
            Assert.Throws<ArgumentException>(() => gpu.DotProduct(five, three)).Message);
        Assert.Equal(Assert.Throws<ArgumentException>(() => cpu.DotProduct(three, five)).Message,
            Assert.Throws<ArgumentException>(() => gpu.DotProduct(three, five)).Message);
    }

    [SkippableFact]
    public void EagerResidentBinary_ReuploadsVersionBumpedInput()
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var left = new Tensor<float>([1f, 2f, 3f, 4f], [4]);
        var right = new Tensor<float>([2f, 2f, 2f, 2f], [4]);

        var warm = gpu.TensorAdd(left, right).ToArray();
        Assert.Equal(3f, warm[0], 5);

        // SetFlat bumps Version while leaving the previous resident pointer attached. The eager
        // resident shortcut must reject that stale snapshot and let the normal upload path refresh it.
        left[0] = 10f;
        var refreshed = gpu.TensorAdd(left, right).ToArray();

        Assert.Equal(12f, refreshed[0], 5);
        Assert.Equal(4f, refreshed[1], 5);
    }

    [SkippableTheory]
    [InlineData(12, 64, 256)]   // AiDotNet #1804: N-BEATS forecast [H, B] -> permuted [B, H]
    [InlineData(12, 12, 256)]   // square: the permuted view has the same shape as its source
    public void EagerResidentBinary_PermutedResidentOperands_MatchCpu(int rows, int cols, int inner)
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var cpu = new CpuEngine();
        Tensor<float> Make(int r, int c, int seed) =>
            new Tensor<float>(Enumerable.Range(0, r * c).Select(i => DeterministicValue(seed + i)).ToArray(), [r, c]);
        var weights = Make(rows, inner, 1);
        var thetaA = Make(inner, cols, 50_000);
        var thetaB = Make(inner, cols, 90_000);

        // Each operand is a permuted VIEW of a matmul result. On the GPU engine the matmul result is
        // device-resident and its permute shares that buffer, so the eager resident shortcut sees two
        // live device buffers that hold the SOURCE [rows, cols] layout, not the view's [cols, rows].
        foreach (bool subtract in new[] { false, true })
        {
            Tensor<float> Run(IEngine e, bool contiguousLeft)
            {
                var left = contiguousLeft
                    ? e.TensorMatMul(Make(cols, inner, 7), Make(inner, rows, 9))
                    : e.TensorPermute(e.TensorMatMul(weights, thetaA), new[] { 1, 0 });
                var right = e.TensorPermute(e.TensorMatMul(weights, thetaB), new[] { 1, 0 });
                return subtract ? e.TensorSubtract(left, right) : e.TensorAdd(left, right);
            }

            foreach (bool contiguousLeft in new[] { false, true })
            {
                var expected = Run(cpu, contiguousLeft).ToArray();
                var actual = Run(gpu, contiguousLeft).ToArray();
                Assert.Equal(expected.Length, actual.Length);
                for (int i = 0; i < expected.Length; i++)
                {
                    // The operands are GEMM results (O(1) magnitude) whose float32 summation order differs
                    // between the GPU and CPU, so an element that nearly cancels carries ~1e-6 absolute
                    // round-off that a relative bound cannot absorb. A layout error is O(1) (1 to 36 on
                    // these shapes before the fix), five orders above this bound.
                    Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4f * (1f + Math.Abs(expected[i])),
                        $"{(subtract ? "Subtract" : "Add")} contiguousLeft={contiguousLeft} [{rows},{cols}] index {i}: " +
                        $"cpu={expected[i]} gpu={actual[i]}");
                }
            }
        }
    }
    [SkippableFact]
    public void IEngineReduceSum_InnermostAxisOfPermutedResidentView_MatchesCpu_AndLeavesSourceIntact()
    {
        SkipIfNoDirectGpu();
        IEngine gpu = Gpu;   // AiDotNet calls the engine through IEngine: the explicit implementation is the path under test
        IEngine cpu = new CpuEngine();
        Tensor<float> Make(int r, int c, int seed) =>
            new Tensor<float>(Enumerable.Range(0, r * c).Select(i => DeterministicValue(seed + i)).ToArray(), [r, c]);
        var weights = Make(12, 256, 1);
        var theta = Make(256, 64, 50_000);

        // [12,64] device-resident matmul result, then a permuted [64,12] view of it. Reducing the view's
        // innermost axis takes the raw-upload SumAxis kernel, which read the view's shared source buffer
        // as if it were the view (#1090: off by 3.7).
        var expected = cpu.ReduceSum(cpu.TensorPermute(cpu.TensorMatMul(weights, theta), new[] { 1, 0 }), new[] { 1 }, false).ToArray();
        var source = gpu.TensorMatMul(weights, theta);
        var actual = gpu.ReduceSum(gpu.TensorPermute(source, new[] { 1, 0 }), new[] { 1 }, false).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4f * (1f + Math.Abs(expected[i])),
                $"ReduceSum(view) row {i}: cpu={expected[i]} gpu={actual[i]}");

        // The view shares its source's backing array, which keys the upload caches. Uploading the view must
        // not overwrite the source's cached buffer: reducing the SOURCE afterwards must still be right.
        var expectedSource = cpu.ReduceSum(cpu.TensorMatMul(weights, theta), new[] { 1 }, false).ToArray();
        var actualSource = gpu.ReduceSum(source, new[] { 1 }, false).ToArray();
        for (int i = 0; i < expectedSource.Length; i++)
            Assert.True(Math.Abs(expectedSource[i] - actualSource[i]) <= 1e-4f * (1f + Math.Abs(expectedSource[i])),
                $"ReduceSum(source) row {i} after the view upload: cpu={expectedSource[i]} gpu={actualSource[i]}");
    }
    [SkippableTheory]
    [InlineData(1, 65536)]     // one long row: the old one-thread-per-row kernel ran it serially
    [InlineData(8, 1_000_000)] // few, very long rows
    [InlineData(256, 64)]      // N-BEATS bias-gradient shape (AiDotNet #1804)
    [InlineData(1000, 32)]     // shortest row the block-per-row kernel takes
    [InlineData(1000, 31)]     // longest row that stays on the one-thread-per-row kernel
    [InlineData(100000, 2)]    // many tiny rows
    public void IEngineReduceSum_InnermostAxis_MatchesExactRowSums(int rows, int columns)
    {
        SkipIfNoDirectGpu();
        IEngine gpu = Gpu;
        var data = new float[rows * columns];
        for (int i = 0; i < data.Length; i++) data[i] = DeterministicValue(i);
        var actual = gpu.ReduceSum(new Tensor<float>(data, [rows, columns]), new[] { 1 }, false).ToArray();

        Assert.Equal(rows, actual.Length);
        for (int r = 0; r < rows; r++)
        {
            double exact = 0;
            for (int c = 0; c < columns; c++) exact += data[r * columns + c];
            // float32 accumulation over up to 1e6 terms in either order: bound relative to the row's
            // magnitude. A wrong row or a dropped element is O(1) off.
            Assert.True(Math.Abs(actual[r] - exact) <= 1e-4 * (1 + Math.Abs(exact)) + 1e-6 * columns,
                $"[{rows},{columns}] row {r}: exact={exact} gpu={actual[r]}");
        }
    }
    [SkippableFact]
    public void MultiTensorSumOfSquaresAndClip_MatchExactValues_AndDetectNonFinite()
    {
        SkipIfNoDirectGpu();
        var cuda = Gpu.TestBackend as AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend;
        Skip.If(cuda is null, "Multi-tensor gradient kernels are CUDA-only.");

        // Ragged sizes across 256-element boundaries; the gradient table now chunks by 4096 (#1106), see the next test.
        int[] sizes = { 1, 255, 256, 257, 4096, 300_000 };
        var host = sizes.Select((n, t) => Enumerable.Range(0, n).Select(i => DeterministicValue(t * 1_000_003 + i)).ToArray()).ToArray();
        double exact = host.Sum(a => a.Sum(v => (double)v * v));
        var buffers = host.Select(a => cuda!.AllocateBuffer(a)).ToList();
        var sumSq = cuda!.AllocateBuffer(AiDotNet.Tensors.Engines.Gpu.DeterministicGradientNorm.RecordWords);
        var scale = cuda.AllocateBuffer(1);
        try
        {
            double Read() => BitConverter.ToDouble(cuda.DownloadByteBuffer(sumSq, sizeof(double)), 0);

            ((IMultiTensorKernels)cuda).MultiTensorSumOfSquares(buffers, sizes, sumSq);
            // Each float4's four squares are summed in float before the double accumulation (FP64 is 1/64 rate on
            // consumer GPUs), so the sum carries float rounding: ~1e-7 relative, far inside what a clip norm needs.
            Assert.True(Math.Abs(Read() - exact) <= 1e-6 * exact, $"sum of squares {Read()} vs exact {exact}");

            // clip_grad_norm_: every element scaled by min(1, max / (norm + 1e-6)).
            double norm = Math.Sqrt(exact);
            float maxNorm = (float)(norm / 4);
            cuda.ClipScaleFromSumOfSquares(sumSq, maxNorm, scale);
            cuda.MultiTensorScaleByDeviceScalar(buffers, sizes, scale);
            double coefficient = Math.Min(1.0, maxNorm / (norm + 1e-6));
            for (int t = 0; t < sizes.Length; t++)
            {
                var scaled = cuda.DownloadBuffer(buffers[t]);
                for (int i = 0; i < sizes[t]; i += Math.Max(1, sizes[t] / 64))
                    Assert.True(Math.Abs(scaled[i] - host[t][i] * coefficient) <= 1e-6 * (1 + Math.Abs(host[t][i])),
                        $"tensor {t}[{i}]: {scaled[i]} vs {host[t][i] * coefficient}");
            }

            // 3e30 squared overflows float but not double: still finite, so the step must not be discarded. (A new
            // buffer for tensor 0, which has one element; the cached pointer table must notice the new handle.)
            buffers[0].Dispose();
            buffers[0] = cuda.AllocateBuffer(new[] { 3e30f });
            ((IMultiTensorKernels)cuda).MultiTensorSumOfSquares(buffers, sizes, sumSq);
            Assert.False(double.IsInfinity(Read()) || double.IsNaN(Read()), "a finite gradient read as non-finite");

            // One NaN anywhere makes the whole sum non-finite.
            buffers[0].Dispose();
            buffers[0] = cuda.AllocateBuffer(new[] { float.NaN });
            ((IMultiTensorKernels)cuda).MultiTensorSumOfSquares(buffers, sizes, sumSq);
            Assert.True(double.IsNaN(Read()) || double.IsInfinity(Read()), "a NaN gradient read as finite");

            // The same two cases inside a float4 of an aligned tensor (tensor 4, 4096 elements), where the squares are
            // summed in float: a float overflow there must be redone in double, a NaN must still surface.
            buffers[0].Dispose();
            buffers[0] = cuda.AllocateBuffer(new[] { 0.5f });
            var bigInVector = (float[])host[4].Clone();
            bigInVector[1001] = 3e30f;
            buffers[4].Dispose();
            buffers[4] = cuda.AllocateBuffer(bigInVector);
            ((IMultiTensorKernels)cuda).MultiTensorSumOfSquares(buffers, sizes, sumSq);
            double expectedBig = exact - (double)host[0][0] * host[0][0] + 0.25
                                 - (double)host[4][1001] * host[4][1001] + 9e60;
            Assert.True(Math.Abs(Read() - expectedBig) <= 1e-6 * expectedBig,
                $"a float-overflowing square in a float4: {Read()} vs {expectedBig}");
            var nanInVector = (float[])host[4].Clone();
            nanInVector[2050] = float.NaN;
            buffers[4].Dispose();
            buffers[4] = cuda.AllocateBuffer(nanInVector);
            ((IMultiTensorKernels)cuda).MultiTensorSumOfSquares(buffers, sizes, sumSq);
            Assert.True(double.IsNaN(Read()) || double.IsInfinity(Read()), "a NaN inside a float4 read as finite");
        }
        finally
        {
            foreach (var b in buffers) b.Dispose();
            sumSq.Dispose();
            scale.Dispose();
        }
    }
    /// <summary>
    /// #1106: the multi-tensor norm and scale kernels chunk the gradient table by 4096 elements, read float4s, and
    /// stride a bounded grid over the chunks. Sizes straddle every 4096 / float4 boundary, and one 5M-element tensor
    /// makes 1221 chunks, more than the reduction's 1024-block grid, so the grid-stride wrap is exercised. Every
    /// scaled element is checked, not a sample.
    /// </summary>
    [SkippableFact]
    public void MultiTensorSumOfSquaresAndScale_ChunkTailsAndGridStride_MatchExactValues()
    {
        SkipIfNoDirectGpu();
        var cuda = Gpu.TestBackend as AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend;
        Skip.If(cuda is null, "Multi-tensor gradient kernels are CUDA-only.");

        int[] sizes = { 3, 4, 5, 4095, 4096, 4097, 8191, 8196, 5_000_000 };
        var host = sizes.Select((n, t) => Enumerable.Range(0, n).Select(i => DeterministicValue(t * 7_000_003 + i)).ToArray()).ToArray();
        double exact = host.Sum(a => a.Sum(v => (double)v * v));
        var buffers = host.Select(a => cuda!.AllocateBuffer(a)).ToList();
        var sumSq = cuda!.AllocateBuffer(AiDotNet.Tensors.Engines.Gpu.DeterministicGradientNorm.RecordWords);
        var scale = cuda.AllocateBuffer(1);
        try
        {
            ((IMultiTensorKernels)cuda).MultiTensorSumOfSquares(buffers, sizes, sumSq);
            double got = BitConverter.ToDouble(cuda.DownloadByteBuffer(sumSq, sizeof(double)), 0);
            Assert.True(Math.Abs(got - exact) <= 1e-9 * exact, $"sum of squares {got} vs exact {exact}");

            double norm = Math.Sqrt(exact);
            float maxNorm = (float)(norm / 3);
            cuda.ClipScaleFromSumOfSquares(sumSq, maxNorm, scale);
            float coefficient = cuda.DownloadBuffer(scale)[0];
            Assert.True(Math.Abs(coefficient - maxNorm / (norm + 1e-6)) <= 1e-6, $"coefficient {coefficient}");
            cuda.MultiTensorScaleByDeviceScalar(buffers, sizes, scale);
            for (int t = 0; t < sizes.Length; t++)
            {
                var scaled = cuda.DownloadBuffer(buffers[t]);
                for (int i = 0; i < sizes[t]; i++)
                {
                    float expected = host[t][i] * coefficient;
                    if (scaled[i] != expected)   // build the message only on a mismatch (5M elements)
                        Assert.Fail($"tensor {t} (size {sizes[t]})[{i}]: {scaled[i]} vs {expected}");
                }
            }
        }
        finally
        {
            foreach (var b in buffers) b.Dispose();
            sumSq.Dispose();
            scale.Dispose();
        }
    }

    [SkippableTheory]
    [InlineData(64, 96, 256)]   // N-BEATS first FC layer, batch 64 (AiDotNet #1804)
    [InlineData(7, 13, 5)]      // ragged, below any tile size
    [InlineData(300, 1, 129)]   // degenerate K
    public void MatMulBackward2D_TransposeFlagGemms_MatchCpuGradients(int m, int k, int n)
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        Tensor<float> Make(int r, int c, int seed) =>
            new Tensor<float>(Enumerable.Range(0, r * c).Select(i => DeterministicValue(seed + i)).ToArray(), [r, c]);
        var a = Make(m, k, 11);
        var b = Make(k, n, 22_222);
        var g = Make(m, n, 333_333);

        Skip.IfNot(gpu.TryMatMulBackward2D(g, a, b, out var gradA, out var gradB), "A float backend implementing ITransposedAGemm is required.");
        Assert.NotNull(gradA);
        Assert.NotNull(gradB);

        // Reference in double: dA = G·Bᵀ, dB = Aᵀ·G.
        var ga = gradA.ToArray();
        var gb = gradB.ToArray();
        var ah = a.ToArray(); var bh = b.ToArray(); var gh = g.ToArray();
        for (int i = 0; i < m; i++)
            for (int j = 0; j < k; j++)
            {
                double s = 0; for (int q = 0; q < n; q++) s += (double)gh[i * n + q] * bh[j * n + q];
                Assert.True(Math.Abs(ga[i * k + j] - s) <= 1e-4 * (1 + Math.Abs(s)), $"dA[{i},{j}] gpu={ga[i * k + j]} exact={s}");
            }
        for (int i = 0; i < k; i++)
            for (int j = 0; j < n; j++)
            {
                double s = 0; for (int q = 0; q < m; q++) s += (double)ah[q * k + i] * gh[q * n + j];
                Assert.True(Math.Abs(gb[i * n + j] - s) <= 1e-4 * (1 + Math.Abs(s)), $"dB[{i},{j}] gpu={gb[i * n + j]} exact={s}");
            }
    }

    [SkippableFact]
    public void MatMulTapeGradients_OnGpu_MatchCpu()
    {
        SkipIfNoDirectGpu();
        Tensor<float> Make(int r, int c, int seed) =>
            new Tensor<float>(Enumerable.Range(0, r * c).Select(i => DeterministicValue(seed + i)).ToArray(), [r, c]);
        (float[] dA, float[] dB) Run(IEngine e)
        {
            var a = Make(48, 33, 5);
            var b = Make(33, 17, 70_000);
            using var tape = new GradientTape<float>();
            var y = e.TensorMatMul(a, b);
            var loss = e.ReduceSum(e.TensorMultiply(y, y), null);
            var grads = tape.ComputeGradients(loss, new[] { a, b });
            return (grads[a].ToArray(), grads[b].ToArray());
        }
        var (cpuA, cpuB) = Run(new CpuEngine());
        var (gpuA, gpuB) = Run(Gpu);
        for (int i = 0; i < cpuA.Length; i++)
            Assert.True(Math.Abs(cpuA[i] - gpuA[i]) <= 1e-3f * (1 + Math.Abs(cpuA[i])), $"dA[{i}] cpu={cpuA[i]} gpu={gpuA[i]}");
        for (int i = 0; i < cpuB.Length; i++)
            Assert.True(Math.Abs(cpuB[i] - gpuB[i]) <= 1e-3f * (1 + Math.Abs(cpuB[i])), $"dB[{i}] cpu={cpuB[i]} gpu={gpuB[i]}");
    }

    [SkippableTheory]
    [InlineData(16, 256, 4, 65)]  // a downstream training step (batch 16, seq 256, 4 heads of 64 + normaliser)
    [InlineData(3, 37, 2, 65)]    // a linear-attention scan width (64 + normaliser), seqLen not a multiple of the chunk
    [InlineData(2, 20, 3, 8)]
    [InlineData(2, 33, 2, 64)]
    [InlineData(2, 14, 2, 64)]    // the tile kernel with an even head dim: the odd tile stride keeps banks distinct
    [InlineData(1, 17, 2, 100)]
    [InlineData(1, 15, 2, 100)]   // under 16 steps, the 1024-thread tile: 10,000 state elements, 10 per thread
    [InlineData(1, 17, 1, 108)]   // chunk-parallel, 128-column variant (chunk 3)
    [InlineData(1, 17, 1, 109)]
    [InlineData(1, 17, 1, 128)]
    [InlineData(2, 300, 1, 65)]   // a long sequence: 75 chunk-parallel chunks of 4 (96-column variant)
    [InlineData(1, 1, 2, 65)]     // one step: the 1024-thread tile (under 16 steps)
    [InlineData(1, 15, 1, 108)]   // the widest head the tiled kernel takes (shared 47.8 KB)
    [InlineData(1, 15, 1, 109)]   // one wider, still under 16 steps: the column-slice kernel
    [InlineData(2, 13, 2, 256)]   // the widest head: 8 column slices, 32 rows per thread
    [InlineData(1, 40, 1, 200)]   // chunk-parallel, 256-column variant (chunk 2)
    public void GlaScanBackward_MatchesHostBptt(int batch, int seqLen, int numHeads, int headDim)
    {
        SkipIfNoDirectGpu();
        GlaScanBackwardMatchesHostBptt(batch, seqLen, numHeads, headDim);
    }

    // Outside deterministic mode heads past the tile kernel without a chunk-parallel plan (here: under 16 steps) take the
    // atomic warp-per-row kernel instead of the column slices.
    [SkippableTheory]
    [InlineData(1, 15, 1, 109)]
    [InlineData(2, 13, 2, 256)]
    [InlineData(2, 20, 2, 65)]
    public void GlaScanBackward_NonDeterministicMode_MatchesHostBptt(int batch, int seqLen, int numHeads, int headDim)
    {
        SkipIfNoDirectGpu();
        bool? saved = AiDotNet.Tensors.Helpers.BlasProvider.GetThreadLocalDeterministicMode();
        try
        {
            AiDotNet.Tensors.Helpers.BlasProvider.SetThreadLocalDeterministicMode(false);
            GlaScanBackwardMatchesHostBptt(batch, seqLen, numHeads, headDim);
        }
        finally
        {
            AiDotNet.Tensors.Helpers.BlasProvider.SetThreadLocalDeterministicMode(saved);
        }
    }

    private void GlaScanBackwardMatchesHostBptt(int batch, int seqLen, int numHeads, int headDim)
    {
        int modelDim = numHeads * headDim;
        var shape = new[] { batch, seqLen, modelDim };
        float[] Wave(int n, double phase, double scale) =>
            Enumerable.Range(0, n).Select(i => (float)(Math.Sin(0.37 * (i + 1) + phase) * scale)).ToArray();
        var qd = Wave(batch * seqLen * modelDim, 0.1, 0.4);
        var kd = Wave(batch * seqLen * modelDim, 0.7, 0.4);
        var vd = Wave(batch * seqLen * modelDim, 1.3, 0.5);
        var gd = Wave(batch * seqLen * numHeads, 2.1, 1.0).Select(x => 1f / (1f + MathF.Exp(-2f * x))).ToArray();
        var wd = Wave(batch * seqLen * modelDim, 2.9, 1.0);   // dOut: the gradient of sum(output * w)

        var dq = new float[qd.Length]; var dk = new float[kd.Length]; var dv = new float[vd.Length]; var dg = new float[gd.Length];
        AiDotNet.Tensors.Engines.DirectGpu.Cpu.RecurrenceCpuKernels.GlaBackward(
            wd, qd, kd, vd, gd, dq, dk, dv, dg, batch, seqLen, modelDim, numHeads, headDim);

        IEngine gpu = Gpu;
        var q = new Tensor<float>(qd, shape); var k = new Tensor<float>(kd, shape); var v = new Tensor<float>(vd, shape);
        var g = new Tensor<float>(gd, new[] { batch, seqLen, numHeads });
        var w = new Tensor<float>(wd, shape);
        System.Collections.Generic.Dictionary<Tensor<float>, Tensor<float>> grads;
        using (var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<float>())
        {
            var o = gpu.GlaScanForward(q, k, v, g, numHeads);
            var loss = gpu.ReduceSum(gpu.TensorMultiply(o, w), null);
            grads = tape.ComputeGradients(loss, new[] { q, k, v, g });
        }

        void Match(float[] expected, Tensor<float> actual, string name)
        {
            var a = actual.GetDataArray();
            double scale = expected.Max(x => Math.Abs((double)x)), worst = 0;
            for (int i = 0; i < expected.Length; i++) worst = Math.Max(worst, Math.Abs(expected[i] - a[i]));
            Assert.True(worst <= 1e-4 * Math.Max(scale, 1.0), $"{name}: max |host - gpu| {worst} (scale {scale})");
        }
        Match(dq, grads[q], "dQ");
        Match(dk, grads[k], "dK");
        Match(dv, grads[v], "dV");
        Match(dg, grads[g], "dG");
    }

    [SkippableFact]
    public void FusedLstmSequenceTrain_ForwardAndGradients_MatchDecomposedCpu()
    {
        // TryLstmSequenceTrain (persistent-RNN forward + BPTT kernels, one tape node) against the same LSTM written
        // as per-step CPU ops: output and the gradients of input, both packed weights and the bias.
        SkipIfNoDirectGpu();
        int b = 3, t = 5, inSize = 4, h = 6;
        Tensor<float> Make(int[] shape, int seed, float scale) =>
            new Tensor<float>(Enumerable.Range(0, shape.Aggregate(1, (x, y) => x * y))
                .Select(i => DeterministicValue(seed + i) * scale).ToArray(), shape);
        var x = Make([b, t, inSize], 3, 1f);
        var wIh = Make([4 * h, inSize], 900, 0.4f);
        var wHh = Make([4 * h, h], 1900, 0.4f);
        var bias = Make([4 * h], 2900, 0.2f);

        (float[] y, float[] dx, float[] dwi, float[] dwh, float[] db) Reference()
        {
            var cpu = new CpuEngine();
            using var tape = new GradientTape<float>();
            var hPrev = new Tensor<float>([b, h]);
            var cPrev = new Tensor<float>([b, h]);
            var wiT = cpu.TensorTranspose(wIh); var whT = cpu.TensorTranspose(wHh);
            var bias2 = cpu.Reshape(bias, [1, 4 * h]);
            var steps = new List<Tensor<float>>();
            for (int s = 0; s < t; s++)
            {
                var gates = cpu.TensorAdd(cpu.TensorAdd(cpu.TensorMatMul(cpu.TensorSliceAxis(x, 1, s), wiT),
                    cpu.TensorMatMul(hPrev, whT)), bias2);
                var ig = cpu.Sigmoid(cpu.TensorSlice(gates, [0, 0], [b, h]));
                var fg = cpu.Sigmoid(cpu.TensorSlice(gates, [0, h], [b, h]));
                var gg = cpu.Tanh(cpu.TensorSlice(gates, [0, 2 * h], [b, h]));
                var og = cpu.Sigmoid(cpu.TensorSlice(gates, [0, 3 * h], [b, h]));
                cPrev = cpu.TensorAdd(cpu.TensorMultiply(fg, cPrev), cpu.TensorMultiply(ig, gg));
                hPrev = cpu.TensorMultiply(og, cpu.Tanh(cPrev));
                steps.Add(cpu.Reshape(hPrev, [b, 1, h]));
            }
            var y = cpu.TensorConcatenate(steps.ToArray(), axis: 1);
            var loss = cpu.ReduceSum(cpu.TensorMultiply(y, y), null);
            var g = tape.ComputeGradients(loss, new[] { x, wIh, wHh, bias });
            return (y.ToArray(), g[x].ToArray(), g[wIh].ToArray(), g[wHh].ToArray(), g[bias].ToArray());
        }

        (float[] y, float[] dx, float[] dwi, float[] dwh, float[] db) Fused()
        {
            using var tape = new GradientTape<float>();
            var fused = Gpu.TryLstmSequenceTrain(x, wIh, wHh, bias);
            Skip.If(fused is null, "fused LSTM training op not available on this backend");
            if (fused is not { } y) throw new InvalidOperationException("unreachable: skipped above");
            var loss = Gpu.ReduceSum(Gpu.TensorMultiply(y, y), null);
            var g = tape.ComputeGradients(loss, new[] { x, wIh, wHh, bias });
            return (y.ToArray(), g[x].ToArray(), g[wIh].ToArray(), g[wHh].ToArray(), g[bias].ToArray());
        }

        var expected = Reference();
        var actual = Fused();
        foreach (var (name, e, a) in new[] { ("y", expected.y, actual.y), ("dx", expected.dx, actual.dx),
                     ("dWih", expected.dwi, actual.dwi), ("dWhh", expected.dwh, actual.dwh), ("dBias", expected.db, actual.db) })
        {
            Assert.Equal(e.Length, a.Length);
            for (int i = 0; i < e.Length; i++)
                Assert.True(Math.Abs(e[i] - a[i]) <= 1e-4f * (1 + Math.Abs(e[i])), $"{name}[{i}] cpu={e[i]} gpu={a[i]}");
        }
    }

    [SkippableFact]
    public void AdaptiveAvgPool_NonDividingBins_MatchCpu()
    {
        // 7 -> 4 does not divide: each bin is [floor(o*in/out), ceil((o+1)*in/out)) and neighbours overlap. The GPU
        // kernels ended bins at floor((o+1)*in/out) and dropped rows (parity CNN logits off by 1e-2 vs PyTorch).
        SkipIfNoDirectGpu();
        var input = new Tensor<float>(Enumerable.Range(0, 2 * 3 * 7 * 7).Select(i => DeterministicValue(31 + i)).ToArray(), [2, 3, 7, 7]);
        var cpu = new CpuEngine().AdaptiveAvgPool2D(input, 4, 4).ToArray();
        var gpu = Gpu.AdaptiveAvgPool2D(input, 4, 4).ToArray();
        Assert.Equal(cpu.Length, gpu.Length);
        for (int i = 0; i < cpu.Length; i++)
            Assert.True(Math.Abs(cpu[i] - gpu[i]) <= 1e-5f * (1 + Math.Abs(cpu[i])), $"[{i}] cpu={cpu[i]} gpu={gpu[i]}");
    }

    [SkippableFact]
    public void RectSlices_OnNonLastAxes_ForwardAndAccumulatedGradients_MatchCpu()
    {
        // Two OVERLAPPING rectangles over non-last axes of one tensor (the AdaptiveAveragePoolingLayer
        // pattern): the forward exercises the one-launch rect_slice_nd gather, the backward its scatter and the
        // accumulation of both slices' gradients into the shared input.
        SkipIfNoDirectGpu();
        (float[] s1, float[] s2, float[] dx) Run(IEngine e)
        {
            var x = new Tensor<float>(Enumerable.Range(0, 4 * 3 * 7 * 7).Select(i => DeterministicValue(17 + i)).ToArray(), [4, 3, 7, 7]);
            using var tape = new GradientTape<float>();
            var a = e.TensorSlice(x, [0, 1, 1, 0], [4, 2, 3, 7]);
            var b = e.TensorSlice(x, [1, 0, 2, 2], [3, 3, 4, 4]);
            var loss = e.TensorAdd(e.ReduceSum(e.TensorMultiply(a, a), null), e.ReduceSum(e.TensorMultiply(b, b), null));
            var grads = tape.ComputeGradients(loss, new[] { x });
            return (a.ToArray(), b.ToArray(), grads[x].ToArray());
        }
        var cpu = Run(new CpuEngine());
        // The GPU run must stay on the device: a silent CPU fallback would match the CPU reference trivially.
        bool savedThrowOnFallback = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        (float[] s1, float[] s2, float[] dx) gpu;
        try
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            gpu = Run(Gpu);
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedThrowOnFallback;
        }
        foreach (var (name, c, g) in new[] { ("slice1", cpu.s1, gpu.s1), ("slice2", cpu.s2, gpu.s2), ("dx", cpu.dx, gpu.dx) })
        {
            Assert.Equal(c.Length, g.Length);
            for (int i = 0; i < c.Length; i++)
                Assert.True(Math.Abs(c[i] - g[i]) <= 1e-5f * (1 + Math.Abs(c[i])), $"{name}[{i}] cpu={c[i]} gpu={g[i]}");
        }
    }
    [SkippableFact]
    public void LastAxisWindows_MatchCpuExactly()
    {
        // Windows over the last axis only (the fused-QKV split): starts 0, inside and at the end, a ragged 3-D
        // window and a single column. A non-zero start takes the one-launch row copy from a buffer view (#1106).
        SkipIfNoDirectGpu();
        var cases = new (int[] Shape, int[] Start, int[] Length)[]
        {
            (new[] { 33, 60 }, new[] { 0, 0 }, new[] { 33, 20 }),
            (new[] { 33, 60 }, new[] { 0, 20 }, new[] { 33, 20 }),
            (new[] { 33, 60 }, new[] { 0, 40 }, new[] { 33, 20 }),
            (new[] { 2, 17, 60 }, new[] { 0, 0, 7 }, new[] { 2, 17, 13 }),
            (new[] { 33, 60 }, new[] { 0, 59 }, new[] { 33, 1 }),
        };
        bool savedThrowOnFallback = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            foreach (var (shape, start, length) in cases)
            {
                int n = 1; foreach (int s in shape) n *= s;
                var x = new Tensor<float>(Enumerable.Range(0, n).Select(i => DeterministicValue(5 + i)).ToArray(), shape);
                var cpu = new CpuEngine().TensorSlice(x, start, length).ToArray();
                var gpu = Gpu.TensorSlice(x, start, length).ToArray();
                Assert.Equal(cpu, gpu);
            }
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedThrowOnFallback;
        }
    }

    [SkippableFact]
    public void HardsigmoidBackward_IsBitIdenticalAtBoundariesAndStaysResident()
    {
        SkipIfNoDirectGpu();

        float[] inputValues =
        {
            -3.0f,
            MathF.BitIncrement(-3.0f),
            -1.0f,
            0.0f,
            MathF.BitDecrement(3.0f),
            3.0f
        };
        float[] gradientValues = { 0.1f, -0.2f, 0.3f, -0.4f, 0.7f, -0.9f };
        var input = new Tensor<float>(inputValues, new[] { inputValues.Length });
        var gradient = new Tensor<float>(gradientValues, new[] { gradientValues.Length });
        var cpu = new CpuEngine();
        var gpu = Gpu;

        float[] expected = cpu.HardsigmoidBackward(gradient, input).GetDataArray();
        GpuLaunchProbe.Reset();
        Tensor<float> gpuResult = gpu.HardsigmoidBackward(gradient, input);

        Assert.True(GpuLaunchProbe.Count > 0);
        Assert.Equal(0, GpuLaunchProbe.Readbacks);

        float[] actual = gpuResult.GetDataArray();
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(
                MathCompat.SingleToInt32Bits(expected[i]),
                MathCompat.SingleToInt32Bits(actual[i]));
        }
    }

    [SkippableFact]
    public void RReluEvaluation_ForwardBackward_AreBitIdenticalAndStayResident()
    {
        SkipIfNoDirectGpu();

        float[] inputValues = { -3.0f, -0.75f, -0.0f, 0.0f, 0.25f, 2.0f };
        var input = new Tensor<float>(inputValues, new[] { inputValues.Length });
        const double lower = 0.125;
        const double upper = 0.333;
        float slope = (float)((lower + upper) / 2.0);
        var gpu = Gpu;
        using var tape = new GradientTape<float>();
        tape.BindEngineIfUnset(gpu);

        GpuLaunchProbe.Reset();
        Tensor<float> output = gpu.TensorRReLU(input, lower, upper, training: false);
        var gradients = tape.ComputeGradients(output, sources: new[] { input });

        Assert.True(GpuLaunchProbe.Count > 0);
        Assert.Equal(0, GpuLaunchProbe.Readbacks);
        Assert.True(gradients.TryGetValue(input, out var gradient));

        float[] actualOutput = output.GetDataArray();
        float[] actualGradient = gradient.GetDataArray();
        for (int i = 0; i < inputValues.Length; i++)
        {
            float expectedOutput = inputValues[i] >= 0.0f ? inputValues[i] : slope * inputValues[i];
            float expectedGradient = inputValues[i] >= 0.0f ? 1.0f : slope;
            Assert.Equal(MathCompat.SingleToInt32Bits(expectedOutput), MathCompat.SingleToInt32Bits(actualOutput[i]));
            Assert.Equal(MathCompat.SingleToInt32Bits(expectedGradient), MathCompat.SingleToInt32Bits(actualGradient[i]));
        }
    }

    [SkippableFact]
    public void BroadcastBinary_AcceleratedPaths_RecordAutodiff()
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var operations = new (string Name, Func<Tensor<float>, Tensor<float>, Tensor<float>> Run)[]
        {
            ("add", gpu.TensorAdd),
            ("subtract", gpu.TensorSubtract),
            ("multiply", gpu.TensorMultiply),
            ("divide", gpu.TensorDivide)
        };

        foreach (var operation in operations)
        {
            var a = new Tensor<float>(new[] { 1f, 2f, 3f, 4f, 5f, 6f }, new[] { 2, 3 });
            var b = new Tensor<float>(new[] { 2f, 3f, 4f }, new[] { 1, 3 });
            using var tape = new GradientTape<float>();
            tape.BindEngineIfUnset(gpu);

            var output = operation.Run(a, b);
            Assert.True(tape.EntryCount > 0, $"Broadcast {operation.Name} did not record its GPU forward.");

            var loss = gpu.TensorMeanDiff(output);
            var gradients = tape.ComputeGradients(loss, sources: new[] { a, b });
            Assert.True(gradients.ContainsKey(a), $"Broadcast {operation.Name} omitted the left gradient.");
            Assert.True(gradients.ContainsKey(b), $"Broadcast {operation.Name} omitted the right gradient.");
        }
    }

    [SkippableFact]
    public void ImplicitBroadcast_AllCompatibleShapesStayOnGpu()
    {
        SkipIfNoDirectGpu();
        var cpu = new CpuEngine();
        var gpu = Gpu;
        using var scope = gpu.BeginGpuScope();
        var operations = new (string Name, Func<IEngine, Tensor<float>, Tensor<float>, Tensor<float>> Run)[]
        {
            ("add", static (engine, left, right) => engine.TensorAdd(left, right)),
            ("subtract", static (engine, left, right) => engine.TensorSubtract(left, right)),
            ("multiply", static (engine, left, right) => engine.TensorMultiply(left, right)),
            ("divide", static (engine, left, right) => engine.TensorDivide(left, right))
        };
        var operands = new (Tensor<float> Left, Tensor<float> Right)[]
        {
            // Both operands stretch different axes. None of the historical last-axis/column fast
            // paths can represent this shape, so it exercises the rank-generic TileAxis composition.
            (
                new Tensor<float>(new[] { 0.5f, 1f, 1.5f, 2f, 2.5f, 3f }, new[] { 2, 1, 3 }),
                new Tensor<float>(new[] { 1.25f, 1.5f, 1.75f, 2f }, new[] { 1, 4, 1 })),
            // Rank padding plus a reversed operand order: [3] stretches to [2,1,3].
            (
                new Tensor<float>(new[] { 0.75f, 1.25f, 2.25f }, new[] { 3 }),
                new Tensor<float>(new[] { 1f, 1.5f, 2f, 2.5f, 3f, 3.5f }, new[] { 2, 1, 3 }))
        };

        bool savedThrowOnFallback = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            foreach (var operation in operations)
            foreach (var (left, right) in operands)
            {
                int[] expectedShape = ExpectedBroadcastShape(left.Shape._dims, right.Shape._dims);
                Tensor<float> expected = operation.Run(cpu, left, right);
                Assert.Equal(expectedShape, expected.Shape.ToArray());
                GpuLaunchProbe.Reset();
                Tensor<float> actual = operation.Run(gpu, left, right);

                Assert.True(GpuLaunchProbe.Count > 0,
                    $"Implicit broadcast {operation.Name} launched no GPU work.");
                Assert.Empty(GpuLaunchProbe.Fallbacks);
                Assert.Equal(0, GpuLaunchProbe.Readbacks);
                Assert.Equal(expectedShape, actual.Shape.ToArray());
                AssertTensorClose(expected, actual,
                    $"implicit broadcast {operation.Name} [{string.Join("x", left.Shape._dims)}] " +
                    $"with [{string.Join("x", right.Shape._dims)}]");
            }
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedThrowOnFallback;
        }
    }

    #region Addition Consistency Tests

    [SkippableFact]
    public void Add_RandomData_MatchesCpu()
    {
        SkipIfNoGpu();

        var random = new Random(42);
        const int size = 10000;

        var a = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();
        var b = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();

        // CPU reference
        var cpuResult = new float[size];
        for (int i = 0; i < size; i++)
            cpuResult[i] = a[i] + b[i];

        // GPU result
        var gpuResult = new float[size];
        _backend!.Add(a, b, gpuResult);

        // Compare
        for (int i = 0; i < size; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i]),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}");
        }
    }

    [SkippableFact]
    public void Add_ExtremeValues_MatchesCpu()
    {
        SkipIfNoGpu();

        var testCases = new (float a, float b)[]
        {
            (float.MaxValue / 2, float.MaxValue / 2),
            (float.MinValue / 2, float.MinValue / 2),
            (1e-38f, 1e-38f),
            (-1e-38f, -1e-38f),
            (float.Epsilon, float.Epsilon),
            (1e30f, -1e30f),
            (1e-30f, -1e-30f),
        };

        var a = testCases.Select(t => t.a).ToArray();
        var b = testCases.Select(t => t.b).ToArray();

        var cpuResult = new float[testCases.Length];
        for (int i = 0; i < testCases.Length; i++)
            cpuResult[i] = a[i] + b[i];

        var gpuResult = new float[testCases.Length];
        _backend!.Add(a, b, gpuResult);

        for (int i = 0; i < testCases.Length; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i]),
                $"Mismatch for ({a[i]}, {b[i]}): CPU={cpuResult[i]}, GPU={gpuResult[i]}");
        }
    }

    #endregion

    #region Subtraction Consistency Tests

    [SkippableFact]
    public void Subtract_RandomData_MatchesCpu()
    {
        SkipIfNoGpu();

        var random = new Random(43);
        const int size = 10000;

        var a = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();
        var b = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();

        var cpuResult = new float[size];
        for (int i = 0; i < size; i++)
            cpuResult[i] = a[i] - b[i];

        var gpuResult = new float[size];
        _backend!.Subtract(a, b, gpuResult);

        for (int i = 0; i < size; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i]),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}");
        }
    }

    [SkippableFact]
    public void Subtract_CancellationPrecision_MatchesCpu()
    {
        SkipIfNoGpu();

        // Bug pattern: Catastrophic cancellation
        var a = new float[] { 1.0000001f, 1.0000002f, 1.0000003f };
        var b = new float[] { 1.0000000f, 1.0000001f, 1.0000002f };

        var cpuResult = new float[3];
        for (int i = 0; i < 3; i++)
            cpuResult[i] = a[i] - b[i];

        var gpuResult = new float[3];
        _backend!.Subtract(a, b, gpuResult);

        for (int i = 0; i < 3; i++)
        {
            Assert.True(AreCloseRelative(cpuResult[i], gpuResult[i]),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}");
        }
    }

    #endregion

    #region Multiplication Consistency Tests

    [SkippableFact]
    public void Multiply_RandomData_MatchesCpu()
    {
        SkipIfNoGpu();

        var random = new Random(44);
        const int size = 10000;

        var a = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 20 - 10)).ToArray();
        var b = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 20 - 10)).ToArray();

        var cpuResult = new float[size];
        for (int i = 0; i < size; i++)
            cpuResult[i] = a[i] * b[i];

        var gpuResult = new float[size];
        _backend!.Multiply(a, b, gpuResult);

        for (int i = 0; i < size; i++)
        {
            Assert.True(AreCloseRelative(cpuResult[i], gpuResult[i]),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}");
        }
    }

    [SkippableFact]
    public void Multiply_OverflowCases_MatchesCpu()
    {
        SkipIfNoGpu();

        var a = new float[] { 1e20f, 1e-20f, 1e30f, 1e-30f };
        var b = new float[] { 1e20f, 1e20f, 1e10f, 1e-10f };

        var cpuResult = new float[4];
        for (int i = 0; i < 4; i++)
            cpuResult[i] = a[i] * b[i];

        var gpuResult = new float[4];
        _backend!.Multiply(a, b, gpuResult);

        for (int i = 0; i < 4; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i]) || AreCloseRelative(cpuResult[i], gpuResult[i]),
                $"Mismatch for ({a[i]} * {b[i]}): CPU={cpuResult[i]}, GPU={gpuResult[i]}");
        }
    }

    #endregion

    #region Division Consistency Tests

    [SkippableFact]
    public void Divide_RandomData_MatchesCpu()
    {
        SkipIfNoGpu();

        var random = new Random(45);
        const int size = 10000;

        var a = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();
        // Avoid division by very small numbers
        var b = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 18 + 1) * (random.Next(2) == 0 ? 1 : -1)).ToArray();

        var cpuResult = new float[size];
        for (int i = 0; i < size; i++)
            cpuResult[i] = a[i] / b[i];

        var gpuResult = new float[size];
        _backend!.Divide(a, b, gpuResult);

        for (int i = 0; i < size; i++)
        {
            Assert.True(AreCloseRelative(cpuResult[i], gpuResult[i]),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}, a={a[i]}, b={b[i]}");
        }
    }

    [SkippableFact]
    public void Divide_SpecialCases_MatchesCpu()
    {
        SkipIfNoGpu();

        var testCases = new (float a, float b)[]
        {
            (1.0f, 3.0f),        // Non-terminating decimal
            (1.0f, 7.0f),        // Non-terminating decimal
            (22.0f, 7.0f),       // Pi approximation
            (1.0f, 0.1f),        // 0.1 is not exact in float
            (0.1f, 0.1f),        // Should be 1.0
            (1e10f, 1e-10f),     // Large result
            (1e-10f, 1e10f),     // Small result
        };

        var a = testCases.Select(t => t.a).ToArray();
        var b = testCases.Select(t => t.b).ToArray();

        var cpuResult = new float[testCases.Length];
        for (int i = 0; i < testCases.Length; i++)
            cpuResult[i] = a[i] / b[i];

        var gpuResult = new float[testCases.Length];
        _backend!.Divide(a, b, gpuResult);

        for (int i = 0; i < testCases.Length; i++)
        {
            Assert.True(AreCloseRelative(cpuResult[i], gpuResult[i]),
                $"Mismatch for ({a[i]} / {b[i]}): CPU={cpuResult[i]}, GPU={gpuResult[i]}");
        }
    }

    #endregion

    #region Scalar Multiply Consistency Tests

    [SkippableFact]
    public void ScalarMultiply_RandomData_MatchesCpu()
    {
        SkipIfNoGpu();

        var random = new Random(46);
        const int size = 10000;
        float scalar = (float)(random.NextDouble() * 10 - 5);

        var input = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();

        var cpuResult = new float[size];
        for (int i = 0; i < size; i++)
            cpuResult[i] = input[i] * scalar;

        var gpuResult = new float[size];
        _backend!.ScalarMultiply(input, scalar, gpuResult);

        for (int i = 0; i < size; i++)
        {
            Assert.True(AreCloseRelative(cpuResult[i], gpuResult[i]),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}, scalar={scalar}");
        }
    }

    [SkippableFact]
    public void ScalarMultiply_SpecialScalars_MatchesCpu()
    {
        SkipIfNoGpu();

        float[] scalars = { 0.0f, 1.0f, -1.0f, 0.5f, 2.0f, 1e10f, 1e-10f, -0.001f };
        var input = new float[] { 1.0f, -1.0f, 0.5f, 100.0f, 0.0f };

        foreach (var scalar in scalars)
        {
            var cpuResult = new float[input.Length];
            for (int i = 0; i < input.Length; i++)
                cpuResult[i] = input[i] * scalar;

            var gpuResult = new float[input.Length];
            _backend!.ScalarMultiply(input, scalar, gpuResult);

            for (int i = 0; i < input.Length; i++)
            {
                Assert.True(AreClose(cpuResult[i], gpuResult[i]),
                    $"Mismatch for input[{i}]={input[i]} * {scalar}: CPU={cpuResult[i]}, GPU={gpuResult[i]}");
            }
        }
    }

    #endregion

    #region ReLU Consistency Tests

    [SkippableFact]
    public void ReLU_RandomData_MatchesCpu()
    {
        SkipIfNoGpu();

        var random = new Random(47);
        const int size = 10000;

        var input = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();

        var cpuResult = new float[size];
        for (int i = 0; i < size; i++)
            cpuResult[i] = Math.Max(0, input[i]);

        var gpuResult = new float[size];
        _backend!.ReLU(input, gpuResult);

        for (int i = 0; i < size; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i]),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}, input={input[i]}");
        }
    }

    [SkippableFact]
    public void ReLU_NearZero_MatchesCpu()
    {
        SkipIfNoGpu();

        // Bug pattern: Comparison precision at zero boundary
        var input = new float[]
        {
            1e-10f, -1e-10f, 1e-20f, -1e-20f,
            float.Epsilon, -float.Epsilon,
            float.Epsilon / 2, -float.Epsilon / 2,
            0.0f, -0.0f
        };

        var cpuResult = new float[input.Length];
        for (int i = 0; i < input.Length; i++)
            cpuResult[i] = Math.Max(0, input[i]);

        var gpuResult = new float[input.Length];
        _backend!.ReLU(input, gpuResult);

        for (int i = 0; i < input.Length; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i]),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}, input={input[i]}");
        }
    }

    #endregion

    #region Sigmoid Consistency Tests

    [SkippableFact]
    public void Sigmoid_RandomData_MatchesCpu()
    {
        SkipIfNoGpu();

        var random = new Random(48);
        const int size = 10000;

        var input = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 20 - 10)).ToArray();

        var cpuResult = new float[size];
        for (int i = 0; i < size; i++)
            cpuResult[i] = 1.0f / (1.0f + MathF.Exp(-input[i]));

        var gpuResult = new float[size];
        _backend!.Sigmoid(input, gpuResult);

        for (int i = 0; i < size; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i], 1e-4f),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}, input={input[i]}");
        }
    }

    [SkippableFact]
    public void Sigmoid_ExtremeValues_MatchesCpu()
    {
        SkipIfNoGpu();

        // Bug pattern: Overflow in exp()
        var input = new float[] { -100.0f, -50.0f, -10.0f, 0.0f, 10.0f, 50.0f, 100.0f };

        var cpuResult = new float[input.Length];
        for (int i = 0; i < input.Length; i++)
            cpuResult[i] = 1.0f / (1.0f + MathF.Exp(-input[i]));

        var gpuResult = new float[input.Length];
        _backend!.Sigmoid(input, gpuResult);

        for (int i = 0; i < input.Length; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i], 1e-4f),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}, input={input[i]}");
        }
    }

    #endregion

    #region Tanh Consistency Tests

    [SkippableFact]
    public void Tanh_RandomData_MatchesCpu()
    {
        SkipIfNoGpu();

        var random = new Random(49);
        const int size = 10000;

        var input = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 20 - 10)).ToArray();

        var cpuResult = new float[size];
        for (int i = 0; i < size; i++)
            cpuResult[i] = MathF.Tanh(input[i]);

        var gpuResult = new float[size];
        _backend!.Tanh(input, gpuResult);

        for (int i = 0; i < size; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i], 1e-4f),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}, input={input[i]}");
        }
    }

    [SkippableFact]
    public void Tanh_ExtremeValues_MatchesCpu()
    {
        SkipIfNoGpu();

        var input = new float[] { -100.0f, -20.0f, -5.0f, 0.0f, 5.0f, 20.0f, 100.0f };

        var cpuResult = new float[input.Length];
        for (int i = 0; i < input.Length; i++)
            cpuResult[i] = MathF.Tanh(input[i]);

        var gpuResult = new float[input.Length];
        _backend!.Tanh(input, gpuResult);

        for (int i = 0; i < input.Length; i++)
        {
            Assert.True(AreClose(cpuResult[i], gpuResult[i], 1e-4f),
                $"Mismatch at index {i}: CPU={cpuResult[i]}, GPU={gpuResult[i]}, input={input[i]}");
        }
    }

    #endregion

    #region Data Transfer Integrity Tests

    [SkippableFact]
    public void DataTransfer_PreservesExactBitPattern()
    {
        SkipIfNoGpu();

        // Bug pattern: Data corruption during CPU-GPU transfer
        var input = new float[]
        {
            0.0f, -0.0f,
            1.0f, -1.0f,
            float.MaxValue, float.MinValue,
            float.Epsilon, -float.Epsilon,
            float.PositiveInfinity, float.NegativeInfinity,
            float.NaN,
            CreateSignalingNaN(), // Signaling NaN
            1.23456789f,
            9.87654321f,
        };

        // Use identity operation (multiply by 1)
        var ones = Enumerable.Repeat(1.0f, input.Length).ToArray();
        var result = new float[input.Length];

        _backend!.Multiply(input, ones, result);

        for (int i = 0; i < input.Length; i++)
        {
            if (float.IsNaN(input[i]))
            {
                Assert.True(float.IsNaN(result[i]), $"NaN not preserved at index {i}");
            }
            else if (IsSubnormal(input[i]))
            {
                // GPUs operate in FTZ (Flush-To-Zero) mode by default, which flushes
                // denormalized/subnormal floats to zero. This is standard GPU hardware
                // behavior per IEEE 754 relaxed mode and cannot be changed in code.
                Assert.True(result[i] == 0.0f || result[i] == input[i],
                    $"Subnormal at index {i}: expected 0 or {input[i]}, got {result[i]}");
            }
            else
            {
                Assert.Equal(input[i], result[i]);
            }
        }
    }

    [SkippableFact]
    public void DataTransfer_LargeArray_PreservesAllValues()
    {
        SkipIfNoGpu();

        const int size = 1_000_000;
        var input = new float[size];
        for (int i = 0; i < size; i++)
        {
            // Create predictable but varied values
            input[i] = MathF.Sin(i * 0.001f) * 1000;
        }

        var ones = Enumerable.Repeat(1.0f, size).ToArray();
        var result = new float[size];

        _backend!.Multiply(input, ones, result);

        for (int i = 0; i < size; i++)
        {
            Assert.True(AreClose(input[i], result[i]),
                $"Mismatch at index {i}: expected={input[i]}, actual={result[i]}");
        }
    }

    #endregion

    #region Determinism Tests

    [SkippableFact]
    public void Operations_AreDeterministic()
    {
        SkipIfNoGpu();

        // Bug pattern: Non-deterministic results from GPU
        var random = new Random(50);
        const int size = 10000;

        var a = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 100)).ToArray();
        var b = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 100)).ToArray();

        var result1 = new float[size];
        var result2 = new float[size];
        var result3 = new float[size];

        _backend!.Add(a, b, result1);
        _backend!.Add(a, b, result2);
        _backend!.Add(a, b, result3);

        for (int i = 0; i < size; i++)
        {
            Assert.Equal(result1[i], result2[i]);
            Assert.Equal(result2[i], result3[i]);
        }
    }

    #endregion

    #region Associativity/Commutativity Tests

    [SkippableFact]
    public void Add_IsCommutative()
    {
        SkipIfNoGpu();

        var a = new float[] { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
        var b = new float[] { 10.0f, 20.0f, 30.0f, 40.0f, 50.0f };

        var result1 = new float[5];
        var result2 = new float[5];

        _backend!.Add(a, b, result1);
        _backend!.Add(b, a, result2);

        for (int i = 0; i < 5; i++)
        {
            Assert.Equal(result1[i], result2[i]);
        }
    }

    [SkippableFact]
    public void Multiply_IsCommutative()
    {
        SkipIfNoGpu();

        var a = new float[] { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
        var b = new float[] { 10.0f, 20.0f, 30.0f, 40.0f, 50.0f };

        var result1 = new float[5];
        var result2 = new float[5];

        _backend!.Multiply(a, b, result1);
        _backend!.Multiply(b, a, result2);

        for (int i = 0; i < 5; i++)
        {
            Assert.Equal(result1[i], result2[i]);
        }
    }

    #endregion

    #region Scaled Dot-Product Attention GPU vs CPU Consistency Tests

    [SkippableFact]
    public void ScaledDotProductAttention_CrossAttentionStaysResidentAndMatchesCpu()
    {
        SkipIfNoDirectGpu();

        const int batch = 2, heads = 2, seqQ = 2, seqK = 3, dimension = 3;
        const double scale = 0.75;
        var query = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqQ * dimension).Select(i => -0.2f + 0.03f * i).ToArray(),
            new[] { batch, heads, seqQ, dimension });
        var key = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqK * dimension).Select(i => 0.5f - 0.025f * i).ToArray(),
            new[] { batch, heads, seqK, dimension });
        var value = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqK * dimension).Select(i => -0.1f + 0.04f * i).ToArray(),
            new[] { batch, heads, seqK, dimension });

        var cpu = new CpuEngine();
        var expected = cpu.ScaledDotProductAttention(query, key, value, null, scale, out var expectedWeights);
        var gradOutput = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqQ * dimension).Select(i => 0.3f - 0.02f * i).ToArray(),
            new[] { batch, heads, seqQ, dimension });
        cpu.ScaledDotProductAttentionBackward(gradOutput, query, key, value, expectedWeights, scale,
            out var expectedGradQuery, out var expectedGradKey, out var expectedGradValue);

        var gpu = Gpu;
        using var scope = gpu.BeginGpuScope();
        var actual = ((IEngine)gpu).ScaledDotProductAttention(
            query, key, value, null, scale, out var actualWeights);
        ((IEngine)gpu).ScaledDotProductAttentionBackward(
            gradOutput, query, key, value, actualWeights, scale,
            out var actualGradQuery, out var actualGradKey, out var actualGradValue);

        Assert.Equal(new[] { batch, heads, seqQ, dimension }, actual.Shape.ToArray());
        Assert.Equal(new[] { batch, heads, seqQ, seqK }, actualWeights.Shape.ToArray());
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector),
            "Cross-attention output must remain GPU-resident before host access.");
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualWeights.DataVector),
            "Cross-attention weights must remain GPU-resident before host access.");
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualGradQuery.DataVector),
            "Cross-attention query gradients must remain GPU-resident before host access.");
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualGradKey.DataVector),
            "Cross-attention key gradients must remain GPU-resident before host access.");
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualGradValue.DataVector),
            "Cross-attention value gradients must remain GPU-resident before host access.");

        var expectedData = expected.AsSpan();
        var actualData = actual.AsSpan();
        for (int i = 0; i < expectedData.Length; i++)
            Assert.True(MathF.Abs(expectedData[i] - actualData[i]) <= 2e-5f,
                $"Cross-attention output mismatch at {i}: CPU={expectedData[i]}, GPU={actualData[i]}");

        var expectedWeightData = expectedWeights.AsSpan();
        var actualWeightData = actualWeights.AsSpan();
        for (int i = 0; i < expectedWeightData.Length; i++)
            Assert.True(MathF.Abs(expectedWeightData[i] - actualWeightData[i]) <= 2e-5f,
                $"Cross-attention weight mismatch at {i}: CPU={expectedWeightData[i]}, GPU={actualWeightData[i]}");

        Assert.Equal(expectedGradQuery.Shape, actualGradQuery.Shape);
        Assert.Equal(expectedGradKey.Shape, actualGradKey.Shape);
        Assert.Equal(expectedGradValue.Shape, actualGradValue.Shape);
        AssertTensorClose(expectedGradQuery, actualGradQuery, "query gradient");
        AssertTensorClose(expectedGradKey, actualGradKey, "key gradient");
        AssertTensorClose(expectedGradValue, actualGradValue, "value gradient");
    }

    [SkippableFact]
    public void ScaledDotProductAttention_LogitSoftcap_MatchesCpu()
    {
        SkipIfNoDirectGpu();

        // Gemma-2 attention-logit soft-cap: the GPU kernel must apply softcap*tanh(scaledScore/softcap)
        // before the softmax, byte-for-byte consistent with the CPU path. Large scores + a small cap
        // make the softcap the dominant term (an uncapped run would diverge wildly here).
        const int batch = 2, heads = 2, seqQ = 2, seqK = 3, dimension = 3;
        const double scale = 1.5;
        const double softcap = 2.0;
        var query = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqQ * dimension).Select(i => -0.9f + 0.17f * i).ToArray(),
            new[] { batch, heads, seqQ, dimension });
        var key = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqK * dimension).Select(i => 1.3f - 0.11f * i).ToArray(),
            new[] { batch, heads, seqK, dimension });
        var value = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqK * dimension).Select(i => -0.4f + 0.09f * i).ToArray(),
            new[] { batch, heads, seqK, dimension });

        var cpu = new CpuEngine();
        var expected = cpu.ScaledDotProductAttention(query, key, value, null, scale, out var expectedWeights, softcap);

        var gpu = Gpu;
        using var scope = gpu.BeginGpuScope();
        var actual = ((IEngine)gpu).ScaledDotProductAttention(
            query, key, value, null, scale, out var actualWeights, softcap);

        var expectedData = expected.AsSpan();
        var actualData = actual.AsSpan();
        for (int i = 0; i < expectedData.Length; i++)
            Assert.True(MathF.Abs(expectedData[i] - actualData[i]) <= 2e-5f,
                $"Soft-capped attention output mismatch at {i}: CPU={expectedData[i]}, GPU={actualData[i]}");

        var expectedWeightData = expectedWeights.AsSpan();
        var actualWeightData = actualWeights.AsSpan();
        for (int i = 0; i < expectedWeightData.Length; i++)
            Assert.True(MathF.Abs(expectedWeightData[i] - actualWeightData[i]) <= 2e-5f,
                $"Soft-capped attention weight mismatch at {i}: CPU={expectedWeightData[i]}, GPU={actualWeightData[i]}");
    }

    [SkippableFact]
    public void ScaledDotProductAttention_FullBooleanMaskStaysResidentAndMatchesCpu()
    {
        SkipIfNoDirectGpu();

        const int batch = 2, heads = 2, seqQ = 2, seqK = 3, dimension = 3;
        const double scale = 0.75;
        var query = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqQ * dimension).Select(i => -0.2f + 0.03f * i).ToArray(),
            new[] { batch, heads, seqQ, dimension });
        var key = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqK * dimension).Select(i => 0.5f - 0.025f * i).ToArray(),
            new[] { batch, heads, seqK, dimension });
        var value = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqK * dimension).Select(i => -0.1f + 0.04f * i).ToArray(),
            new[] { batch, heads, seqK, dimension });
        var mask = new Tensor<bool>(
            new[]
            {
                true, false, true, false, true, true,
                true, true, false, true, false, false,
                false, true, true, true, true, false,
                true, false, false, false, true, false
            },
            new[] { batch, heads, seqQ, seqK });
        var gradOutput = new Tensor<float>(
            Enumerable.Range(0, batch * heads * seqQ * dimension).Select(i => 0.3f - 0.02f * i).ToArray(),
            new[] { batch, heads, seqQ, dimension });

        var cpu = new CpuEngine();
        var expected = cpu.ScaledDotProductAttention(query, key, value, mask, scale, out var expectedWeights);
        cpu.ScaledDotProductAttentionBackward(gradOutput, query, key, value, expectedWeights, scale,
            out var expectedGradQuery, out var expectedGradKey, out var expectedGradValue);

        var gpu = Gpu;
        using var scope = gpu.BeginGpuScope();
        var actual = ((IEngine)gpu).ScaledDotProductAttention(
            query, key, value, mask, scale, out var actualWeights);
        ((IEngine)gpu).ScaledDotProductAttentionBackward(
            gradOutput, query, key, value, actualWeights, scale,
            out var actualGradQuery, out var actualGradKey, out var actualGradValue);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector),
            "Masked attention output must remain GPU-resident before host access.");
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualWeights.DataVector),
            "Masked attention weights must remain GPU-resident before host access.");
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualGradQuery.DataVector),
            "Masked attention query gradients must remain GPU-resident before host access.");
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualGradKey.DataVector),
            "Masked attention key gradients must remain GPU-resident before host access.");
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualGradValue.DataVector),
            "Masked attention value gradients must remain GPU-resident before host access.");

        AssertTensorClose(expected, actual, "masked output");
        AssertTensorClose(expectedWeights, actualWeights, "masked weights");
        AssertTensorClose(expectedGradQuery, actualGradQuery, "masked query gradient");
        AssertTensorClose(expectedGradKey, actualGradKey, "masked key gradient");
        AssertTensorClose(expectedGradValue, actualGradValue, "masked value gradient");
    }

    private static void AssertTensorClose(Tensor<float> expected, Tensor<float> actual, string name)
    {
        var expectedData = expected.AsSpan();
        var actualData = actual.AsSpan();
        Assert.Equal(expectedData.Length, actualData.Length);
        for (int i = 0; i < expectedData.Length; i++)
            Assert.True(MathF.Abs(expectedData[i] - actualData[i]) <= 2e-5f,
                $"Cross-attention {name} mismatch at {i}: CPU={expectedData[i]}, GPU={actualData[i]}");
    }

    #endregion

    #region GQA decoder op-composition GPU vs CPU (issue: GGUF decoder wrong on OpenCL)

    // These reproduce the exact op sequence a grouped-query-attention decoder runs on the GPU (Q/K/V/O
    // projection GEMM -> reshape to heads -> 4D permute to [B,H,S,D]) at real model shapes (SmolLM2-135M:
    // hidden 576, 9 heads, head_dim 64). A real GGUF decoder generated garbage on OpenCL while matching
    // llama.cpp on CPU; the existing parity tests covered ScaledDotProductAttention itself but not the ops
    // that FEED it, so the divergence slipped through. Each op is checked independently to localize it.

    [SkippableFact]
    public void TensorPermute_4D_GqaHeadLayout_GpuMatchesCpu()
    {
        SkipIfNoDirectGpu();

        const int b = 1, s = 5, h = 9, d = 64; // [B, S, H, D] -> [B, H, S, D]
        var input = new Tensor<float>(
            Enumerable.Range(0, b * s * h * d).Select(i => -0.5f + 0.001f * i).ToArray(),
            new[] { b, s, h, d });

        var cpu = new CpuEngine();
        var expected = cpu.TensorPermute(input, new[] { 0, 2, 1, 3 });

        var gpu = Gpu;
        using var scope = gpu.BeginGpuScope();
        var actual = ((IEngine)gpu).TensorPermute(input, new[] { 0, 2, 1, 3 });

        Assert.Equal(new[] { b, h, s, d }, actual.Shape.ToArray());
        // TensorPermute returns a strided view by contract; materialize both sides before comparing values
        // (a consumer that mis-materializes the GPU view is exactly the failure being reproduced).
        var e = expected.Contiguous().AsSpan();
        var a = actual.Contiguous().AsSpan();
        for (int i = 0; i < e.Length; i++)
            Assert.True(MathF.Abs(e[i] - a[i]) <= 1e-5f,
                $"4D permute mismatch at {i}: CPU={e[i]}, GPU={a[i]}");
    }

    [SkippableFact]
    public void TensorPermute_4D_OverResidentInput_GpuMatchesCpu()
    {
        SkipIfNoDirectGpu();

        // In a real model the permute INPUT is GPU-resident (it comes from a projection GEMM), so the
        // returned strided view is over a DEVICE buffer. A host-input permute view materializes correctly;
        // this checks the resident case — where a wrong strided materialization would scramble the model's
        // Q/K downstream while all host-input op checks still pass. Residency is forced with a matmul-by-
        // identity (a real GPU op that leaves its output on the device).
        const int b = 1, s = 5, h = 9, d = 64;
        var input = new Tensor<float>(
            Enumerable.Range(0, b * s * h * d).Select(i => -0.5f + 0.001f * i).ToArray(),
            new[] { b, s, h, d });

        var cpu = new CpuEngine();
        var expected = cpu.TensorPermute(input, new[] { 0, 2, 1, 3 });

        var gpu = Gpu;
        using var scope = gpu.BeginGpuScope();
        // Force the input GPU-resident: reshape to [B*S*H, D], matmul by the DxD identity (stays on device),
        // reshape back to [B,S,H,D]. The permute then operates on a device buffer.
        var identity = new Tensor<float>(new float[d * d], new[] { d, d });
        for (int k = 0; k < d; k++) identity[new[] { k, k }] = 1.0f;
        var flat = ((IEngine)gpu).Reshape(input, new[] { b * s * h, d });
        var resident = ((IEngine)gpu).TensorMatMul(flat, identity);
        var residentInput = ((IEngine)gpu).Reshape(resident, new[] { b, s, h, d });
        var actual = ((IEngine)gpu).TensorPermute(residentInput, new[] { 0, 2, 1, 3 });

        Assert.Equal(new[] { b, h, s, d }, actual.Shape.ToArray());
        var e = expected.Contiguous().AsSpan();
        var a = actual.Contiguous().AsSpan();
        for (int i = 0; i < e.Length; i++)
            Assert.True(MathF.Abs(e[i] - a[i]) <= 1e-4f,
                $"resident-input 4D permute mismatch at {i}: CPU={e[i]}, GPU={a[i]}");
    }

    [SkippableFact]
    public void Reshape_GqaHeadSplit_GpuMatchesCpu()
    {
        SkipIfNoDirectGpu();

        const int s = 5, hidden = 576; // [S, hidden] -> [1, S, 9, 64]
        var input = new Tensor<float>(
            Enumerable.Range(0, s * hidden).Select(i => -0.5f + 0.0007f * i).ToArray(),
            new[] { s, hidden });

        var cpu = new CpuEngine();
        var expected = cpu.Reshape(input, new[] { 1, s, 9, 64 });

        var gpu = Gpu;
        using var scope = gpu.BeginGpuScope();
        var actual = ((IEngine)gpu).Reshape(input, new[] { 1, s, 9, 64 });

        Assert.Equal(new[] { 1, s, 9, 64 }, actual.Shape.ToArray());
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
            Assert.True(MathF.Abs(e[i] - a[i]) <= 1e-5f,
                $"reshape mismatch at {i}: CPU={e[i]}, GPU={a[i]}");
    }

    [SkippableFact]
    public void TensorMatMul_GqaProjection_GpuMatchesCpu()
    {
        SkipIfNoDirectGpu();

        const int rows = 5, hidden = 576; // [rows, hidden] x [hidden, hidden]
        var input = new Tensor<float>(
            Enumerable.Range(0, rows * hidden).Select(i => -0.3f + 0.0005f * (i % 97)).ToArray(),
            new[] { rows, hidden });
        var weights = new Tensor<float>(
            Enumerable.Range(0, hidden * hidden).Select(i => -0.2f + 0.0003f * (i % 89)).ToArray(),
            new[] { hidden, hidden });

        var cpu = new CpuEngine();
        var expected = cpu.TensorMatMul(input, weights);

        var gpu = Gpu;
        using var scope = gpu.BeginGpuScope();
        var actual = ((IEngine)gpu).TensorMatMul(input, weights);

        Assert.Equal(new[] { rows, hidden }, actual.Shape.ToArray());
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
            Assert.True(MathF.Abs(e[i] - a[i]) <= 2e-4f,
                $"projection matmul mismatch at {i}: CPU={e[i]}, GPU={a[i]}");
    }

    // Regression guard tied to the real-GGUF-decoder GPU divergence investigation. Measures a
    // decoder FFN-gate GEMM ([seq, hidden] x [hidden, intermediate], K=576) on GPU against a
    // double-precision reference and pins two facts established while diagnosing why the
    // SmolLM2-135M GPU forward flipped a near-tie first-token argmax:
    //   1. The GPU GEMM is as accurate as the CPU fp32 GEMM vs the double reference (~6e-7 vs
    //      ~4.5e-7 at K=576) — the GPU GEMM is NOT a precision deficit, so a build-flag change
    //      cannot be the fix for the argmax flip.
    //   2. The default aggressive fast-math flags do NOT degrade this GEMM: with and without
    //      OpenClBuildOptions.PreciseMath the error is identical (the accumulation is not
    //      reassociated by -cl-fast-relaxed-math). This documents that AIDOTNET_GPU_PRECISE_MATH
    //      is not the lever for decoder GEMM parity, so future work looks elsewhere (accumulated
    //      cross-layer rounding at a genuine near-tie) rather than re-chasing GEMM precision.
    [SkippableFact]
    public void TensorMatMul_DecoderFfnGate_GpuGemmIsAsAccurateAsCpuAndFlagInvariant()
    {
        SkipIfNoDirectGpu();

        // SmolLM2-135M FFN gate shape: hidden=576 (K), intermediate=1536 (N), a short prefill row block.
        const int seq = 16, hidden = 576, inter = 1536;
        // Post-RMSNorm activations are ~O(1); gate weights ~O(0.03). Deterministic, non-trivial spread
        // so the length-576 accumulation actually exercises rounding rather than cancelling to zero.
        var input = new Tensor<float>(
            Enumerable.Range(0, seq * hidden)
                .Select(i => MathF.Sin(0.017f * ((i * 31) % 613)) * 1.1f).ToArray(),
            new[] { seq, hidden });
        var weights = new Tensor<float>(
            Enumerable.Range(0, hidden * inter)
                .Select(i => 0.031f * MathF.Cos(0.011f * ((i * 17) % 761))).ToArray(),
            new[] { hidden, inter });

        // Double-precision reference: the ground truth the fp32 GPU accumulation is graded against.
        // Index the contiguous backing spans directly — the [r,k] indexer would allocate a throwaway
        // int[] per element (~28M arrays across the triple loop).
        var reference = new double[seq * inter];
        var inputSpan = input.AsSpan();
        var weightSpan = weights.AsSpan();
        for (int r = 0; r < seq; r++)
            for (int c = 0; c < inter; c++)
            {
                double acc = 0.0;
                for (int k = 0; k < hidden; k++)
                    acc += (double)inputSpan[r * hidden + k] * weightSpan[k * inter + c];
                reference[r * inter + c] = acc;
            }

        bool savedPrecise = OpenClBuildOptions.PreciseMath;
        bool savedThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;

            // CPU fp32 error vs the double reference — the accuracy bar the GPU must merely MATCH,
            // not beat. If GPU is as accurate as CPU, any argmax divergence is a genuine near-tie
            // (independent rounding), not a GPU precision deficit that a build flag can fix.
            var cpu = new CpuEngine();
            var cpuResult = cpu.TensorMatMul(input, weights);
            var cpuSpan = cpuResult.AsSpan();
            float cpuErr = 0f;
            for (int i = 0; i < cpuSpan.Length; i++)
            {
                float d = MathF.Abs((float)(cpuSpan[i] - reference[i]));
                if (d > cpuErr) cpuErr = d;
            }

            float fastErr = MaxAbsGemmError(input, weights, reference, precise: false);
            float preciseErr = MaxAbsGemmError(input, weights, reference, precise: true);

            // The GPU GEMM (default fast-math) must be as accurate as the CPU GEMM against the
            // double reference (a small slack for independent rounding). This is the real contract:
            // GPU is not allowed to be materially LESS accurate than CPU. It documents that the
            // observed decoder argmax flip is NOT a fixable GPU-GEMM precision deficit.
            Assert.True(fastErr <= cpuErr * 4f + 1e-6f,
                $"GPU fast-math GEMM error ({fastErr}) must be within 4x of CPU fp32 error ({cpuErr}) vs double; " +
                $"precise-math error ({preciseErr}).");

            // Fact #2: fast-math and precise-math produce the SAME GEMM accuracy — the aggressive
            // flags do not reassociate this accumulation, so AIDOTNET_GPU_PRECISE_MATH is not a
            // lever for decoder GEMM parity. (Measured identical to 4 sig figs: both ~5.9e-7.)
            Assert.True(MathF.Abs(fastErr - preciseErr) <= 1e-7f,
                $"fast-math ({fastErr}) and precise-math ({preciseErr}) GEMM errors should match: " +
                "the fast-math flags do not affect this accumulation.");
        }
        finally
        {
            OpenClBuildOptions.PreciseMath = savedPrecise;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedThrow;
        }
    }

    // Runs one GPU GEMM under the requested math mode against a double-precision reference and
    // returns the max abs error. A fresh engine is built after setting PreciseMath because the
    // build flags are captured at backend construction and the compiled-program cache is keyed by
    // build options, so each mode compiles/loads its own kernel binary.
    private static float MaxAbsGemmError(Tensor<float> input, Tensor<float> weights, double[] reference, bool precise)
    {
        OpenClBuildOptions.PreciseMath = precise;
        using var gpu = new DirectGpuTensorEngine();
        using var scope = gpu.BeginGpuScope();
        var result = ((IEngine)gpu).TensorMatMul(input, weights);
        var span = result.AsSpan();
        float max = 0f;
        for (int i = 0; i < span.Length; i++)
        {
            float diff = MathF.Abs((float)(span[i] - reference[i]));
            if (diff > max) max = diff;
        }
        return max;
    }

    // Root-cause repro for the real-GGUF-decoder GPU garbage: a layer registers its weight tensor as a
    // persistent GPU buffer at construction (with RANDOM init values), then loads the real pretrained
    // weights by copying them IN PLACE into the same tensor and calling InvalidatePersistentTensor to force
    // a GPU re-upload (exactly what DenseLayer.SetParameters does). If that refresh does not reach the buffer
    // the fused-linear forward reads, the GPU multiplies by the stale random weights — which flipped the
    // SmolLM2-135M first token 7042 -> 32084. This test asserts the post-load FusedLinear on GPU matches the
    // CPU reference computed with the loaded weights.
    [SkippableFact]
    public void FusedLinear_PersistentWeightMutatedInPlace_UsesLoadedNotStaleWeights()
    {
        SkipIfNoDirectGpu();

        const int M = 4, K = 8, N = 6;
        var randomInit = Enumerable.Range(0, K * N).Select(i => -0.5f + 0.017f * (i % 13)).ToArray();
        var loaded = Enumerable.Range(0, K * N).Select(i => 0.3f - 0.021f * (i % 11)).ToArray();
        var x = new Tensor<float>(
            Enumerable.Range(0, M * K).Select(i => 0.1f * (i % 7) - 0.2f).ToArray(), new[] { M, K });
        var bias = new Tensor<float>(new float[N], new[] { N });

        // CPU reference: what the forward MUST produce (input @ loadedWeights + 0).
        var cpu = new CpuEngine();
        var cpuOut = cpu.FusedLinear(
            x, new Tensor<float>((float[])loaded.Clone(), new[] { K, N }), bias, FusedActivationType.None);

        // No BeginGpuScope: mirrors real model construction/load/forward, which set the engine as Current
        // but do not open a residency scope. The persistent-buffer refresh must work in this mode too.
        var gpu = Gpu;

        // Construction: weight tensor holds RANDOM init; register it as a persistent GPU buffer.
        var w = new Tensor<float>((float[])randomInit.Clone(), new[] { K, N });
        ((IEngine)gpu).RegisterPersistentTensor(w, PersistentTensorRole.Weights);

        // SetParameters (GroupedQueryAttentionLayer style): load the real weights via the flat indexer,
        // which BUMPS the tensor Version, and DO NOT call InvalidatePersistentTensor. The persistent
        // weight-buffer cache must notice the version change and re-upload; otherwise the fused linear
        // multiplies by the stale random buffer uploaded at registration.
        for (int i = 0; i < loaded.Length; i++) w[i] = loaded[i];

        // Forward: the fused linear must see the loaded weights, not the stale random upload.
        var gpuOut = ((IEngine)gpu).FusedLinear(x, w, bias, FusedActivationType.None);

        var g = gpuOut.Contiguous().AsSpan();
        var c = cpuOut.AsSpan();
        for (int i = 0; i < c.Length; i++)
            Assert.True(MathF.Abs(g[i] - c[i]) <= 1e-4f,
                $"idx {i}: GPU={g[i]} CPU={c[i]} — persistent weight buffer served stale random weights " +
                "after an in-place, Version-bumping weight load with no explicit InvalidatePersistentTensor.");
    }

    // Training scenario for the version-aware persistent weight cache: a forward populates (warms) the
    // persistent GPU buffer, THEN an optimizer step updates the weights in place (as a CPU-side parameter
    // step does — DenseLayer.UpdateParameters mutates via Engine.TensorSubtractInPlace, bumping Version).
    // The next forward must reflect the updated weights, not the warm-cached pre-step values — otherwise the
    // model would train against frozen weights (loss goes flat). Distinct from the load-then-forward repro:
    // here the cache is already warm and stamped BEFORE the mutation, so it exercises the re-upload-on-stale
    // path rather than the first-upload path.
    [SkippableFact]
    public void FusedLinear_PersistentWeightUpdatedAfterWarmCache_ReflectsUpdate()
    {
        SkipIfNoDirectGpu();

        const int M = 4, K = 8, N = 6;
        var w0 = Enumerable.Range(0, K * N).Select(i => -0.5f + 0.017f * (i % 13)).ToArray();
        var x = new Tensor<float>(
            Enumerable.Range(0, M * K).Select(i => 0.1f * (i % 7) - 0.2f).ToArray(), new[] { M, K });
        var bias = new Tensor<float>(new float[N], new[] { N });

        var gpu = Gpu;
        var w = new Tensor<float>((float[])w0.Clone(), new[] { K, N });
        ((IEngine)gpu).RegisterPersistentTensor(w, PersistentTensorRole.Weights);

        // Forward #1 warms + version-stamps the persistent buffer (mirrors a training step's forward).
        var warm = ((IEngine)gpu).FusedLinear(x, w, bias, FusedActivationType.None);
        _ = warm.Contiguous().AsSpan().ToArray();

        // Optimizer step: update the weights in place via the Version-bumping indexer, no re-register/invalidate.
        for (int i = 0; i < w.Length; i++) w[i] = w0[i] - 0.05f;

        // Forward #2 must use the stepped weights.
        var stepped = ((IEngine)gpu).FusedLinear(x, w, bias, FusedActivationType.None);

        var expected = new CpuEngine().FusedLinear(
            x, new Tensor<float>(w0.Select(v => v - 0.05f).ToArray(), new[] { K, N }), bias, FusedActivationType.None);
        var g = stepped.Contiguous().AsSpan();
        var c = expected.AsSpan();
        for (int i = 0; i < c.Length; i++)
            Assert.True(MathF.Abs(g[i] - c[i]) <= 1e-4f,
                $"idx {i}: GPU={g[i]} CPU={c[i]} — a post-warm-cache weight update was not reflected on GPU " +
                "(model would train against frozen weights).");
    }

    #endregion

    #region TensorMatMul GPU vs CPU Consistency Tests

    [SkippableFact]
    public void TensorMatMul_GemvAboveClBlastIndirectThreshold_GpuMatchesCpu()
    {
        SkipIfNoDirectGpu();

        const int rows = 512;
        const int cols = 64;
        var weights = Enumerable.Range(0, rows * cols)
            .Select(i => DeterministicValue(i + 304))
            .ToArray();
        var query = Enumerable.Range(0, cols)
            .Select(i => DeterministicValue(i + 10_000))
            .ToArray();

        var a = new Tensor<float>(weights, new[] { rows, cols });
        var b = new Tensor<float>(query, new[] { cols, 1 });

        var cpuEngine = new CpuEngine();
        var gpuEngine = Gpu;
        var cpuResult = cpuEngine.TensorMatMul(a, b);
        var gpuResult = gpuEngine.TensorMatMul(a, b);

        Assert.Equal(cpuResult.Shape, gpuResult.Shape);
        for (int i = 0; i < cpuResult.Length; i++)
        {
            float expected = cpuResult.GetFlat(i);
            float actual = gpuResult.GetFlat(i);
            float tolerance = 1e-4f + MathF.Abs(expected) * 1e-4f;
            Assert.True(MathF.Abs(expected - actual) <= tolerance,
                $"TensorMatMul GEMV mismatch at {i}: CPU={expected}, GPU={actual}");
        }
    }

    #endregion

    #region TensorLerp GPU vs CPU Consistency Tests

    [SkippableFact]
    public void TensorLerp_GpuMatchesCpu()
    {
        SkipIfNoDirectGpu();

        var random = new Random(42);
        const int size = 1000;

        var aData = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();
        var bData = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();

        var a = new Tensor<float>(new[] { size });
        var b = new Tensor<float>(new[] { size });
        for (int i = 0; i < size; i++)
        {
            a.SetFlat(i, aData[i]);
            b.SetFlat(i, bData[i]);
        }

        float t = 0.3f;

        // CPU reference
        var cpuEngine = new CpuEngine();
        var cpuResult = ((IEngine)cpuEngine).TensorLerp(a, b, t);

        // GPU via DirectGpuTensorEngine (falls back to CPU if no GPU)
        var gpuEngine = Gpu;
        var gpuResult = ((IEngine)gpuEngine).TensorLerp(a, b, t);

        // Compare
        Assert.Equal(cpuResult.Shape, gpuResult.Shape);
        for (int i = 0; i < size; i++)
        {
            Assert.True(AreClose(cpuResult.GetFlat(i), gpuResult.GetFlat(i)),
                $"TensorLerp mismatch at index {i}: CPU={cpuResult.GetFlat(i)}, GPU={gpuResult.GetFlat(i)}");
        }
    }

    [SkippableFact]
    public void TensorLerp_BoundaryInterpolation_GpuMatchesCpu()
    {
        SkipIfNoDirectGpu();

        var a = new Tensor<float>(new[] { 4 });
        var b = new Tensor<float>(new[] { 4 });
        a.SetFlat(0, 1f); a.SetFlat(1, 2f); a.SetFlat(2, 3f); a.SetFlat(3, 4f);
        b.SetFlat(0, 10f); b.SetFlat(1, 20f); b.SetFlat(2, 30f); b.SetFlat(3, 40f);

        var cpuEngine = new CpuEngine();
        var gpuEngine = Gpu;

        // t=0 should return a, t=1 should return b
        var cpuAt0 = ((IEngine)cpuEngine).TensorLerp(a, b, 0f);
        var gpuAt0 = ((IEngine)gpuEngine).TensorLerp(a, b, 0f);

        var cpuAt1 = ((IEngine)cpuEngine).TensorLerp(a, b, 1f);
        var gpuAt1 = ((IEngine)gpuEngine).TensorLerp(a, b, 1f);

        for (int i = 0; i < 4; i++)
        {
            Assert.True(AreClose(cpuAt0.GetFlat(i), gpuAt0.GetFlat(i)),
                $"TensorLerp(t=0) mismatch at {i}: CPU={cpuAt0.GetFlat(i)}, GPU={gpuAt0.GetFlat(i)}");
            Assert.True(AreClose(cpuAt1.GetFlat(i), gpuAt1.GetFlat(i)),
                $"TensorLerp(t=1) mismatch at {i}: CPU={cpuAt1.GetFlat(i)}, GPU={gpuAt1.GetFlat(i)}");
        }
    }

    #endregion

    #region TensorAddScaled GPU vs CPU Consistency Tests

    [SkippableFact]
    public void TensorAddScaled_GpuMatchesCpu()
    {
        SkipIfNoDirectGpu();

        var random = new Random(42);
        const int size = 1000;

        var aData = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();
        var bData = Enumerable.Range(0, size).Select(_ => (float)(random.NextDouble() * 200 - 100)).ToArray();

        var a = new Tensor<float>(new[] { size });
        var b = new Tensor<float>(new[] { size });
        for (int i = 0; i < size; i++)
        {
            a.SetFlat(i, aData[i]);
            b.SetFlat(i, bData[i]);
        }

        float scaleA = 0.7f;
        float scaleB = 0.3f;

        // CPU reference
        var cpuEngine = new CpuEngine();
        var cpuResult = ((IEngine)cpuEngine).TensorAddScaled(a, b, scaleA, scaleB);

        // GPU via DirectGpuTensorEngine
        var gpuEngine = Gpu;
        var gpuResult = ((IEngine)gpuEngine).TensorAddScaled(a, b, scaleA, scaleB);

        // Compare
        Assert.Equal(cpuResult.Shape, gpuResult.Shape);
        for (int i = 0; i < size; i++)
        {
            Assert.True(AreClose(cpuResult.GetFlat(i), gpuResult.GetFlat(i)),
                $"TensorAddScaled mismatch at index {i}: CPU={cpuResult.GetFlat(i)}, GPU={gpuResult.GetFlat(i)}");
        }
    }

    [SkippableFact]
    public void TensorAddScaled_DiffusionNoiseMixing_GpuMatchesCpu()
    {
        SkipIfNoDirectGpu();

        // Simulate diffusion noise mixing: alpha * signal + sigma * noise
        var random = new Random(123);
        const int size = 512;

        var signal = new Tensor<float>(new[] { size });
        var noise = new Tensor<float>(new[] { size });
        for (int i = 0; i < size; i++)
        {
            signal.SetFlat(i, (float)(random.NextDouble() * 2 - 1));
            noise.SetFlat(i, (float)(random.NextDouble() * 2 - 1));
        }

        float alpha = 0.95f;  // signal weight
        float sigma = 0.05f;  // noise weight

        var cpuEngine = new CpuEngine();
        var gpuEngine = Gpu;

        var cpuResult = ((IEngine)cpuEngine).TensorAddScaled(signal, noise, alpha, sigma);
        var gpuResult = ((IEngine)gpuEngine).TensorAddScaled(signal, noise, alpha, sigma);

        Assert.Equal(cpuResult.Shape, gpuResult.Shape);
        for (int i = 0; i < size; i++)
        {
            Assert.True(AreClose(cpuResult.GetFlat(i), gpuResult.GetFlat(i)),
                $"Diffusion mixing mismatch at {i}: CPU={cpuResult.GetFlat(i)}, GPU={gpuResult.GetFlat(i)}");
        }
    }

    [SkippableFact]
    public void NchwcReorder_RoundTripStaysResidentAndIsBitExact()
    {
        SkipIfNoDirectGpu();
        const int n = 1, c = 16, h = 2, w = 3;
        var data = Enumerable.Range(0, n * c * h * w)
            .Select(i => Int32BitsToSingleCompat(unchecked((int)(0x3F000000u + (uint)i))))
            .ToArray();
        var source = new Tensor<float>((float[])data.Clone(), new[] { n, c, h, w });
        var cpu = new CpuEngine();
        var gpu = Gpu;

        var expectedPacked = cpu.ReorderToNchwc(source, TensorLayout.Nchwc8);
        var actualPacked = gpu.ReorderToNchwc(source, TensorLayout.Nchwc8);
        Assert.Equal(TensorLayout.Nchwc8, actualPacked.Layout);
        Assert.NotNull(actualPacked.TryGetGpuBuffer());

        var actualRoundTrip = gpu.ReorderToNchw(actualPacked);
        Assert.Equal(TensorLayout.Nchw, actualRoundTrip.Layout);
        Assert.NotNull(actualRoundTrip.TryGetGpuBuffer());
        Assert.Equal(expectedPacked.GetDataArray(), actualPacked.GetDataArray());
        Assert.Equal(data, actualRoundTrip.GetDataArray());
    }

    [SkippableFact]
    public void IntegerSelectionOps_StayResidentAndMatchCpu()
    {
        SkipIfNoDirectGpu();
        var values = new Tensor<float>(new float[]
        {
            5, 1, 7, 3,
            -2, 9, 4, 8,
            6, 0, -1, 2
        }, new[] { 3, 4 });
        var boundaries = new Tensor<float>(new float[] { -2, 0, 3, 8 }, new[] { 4 });
        var probes = new Tensor<float>(new float[] { -3, -2, 1, 8, 10 }, new[] { 5 });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expectedMax = cpu.TensorArgMax(values, 0);
        var expectedMin = cpu.TensorArgMin(values, 1);
        var expectedBuckets = cpu.TensorBucketize(probes, boundaries, right: true);
        var actualMax = gpu.TensorArgMax(values, 0);
        var actualMin = gpu.TensorArgMin(values, 1);
        var actualBuckets = gpu.TensorBucketize(probes, boundaries, right: true);

        Assert.NotNull(actualMax.TryGetGpuBuffer());
        Assert.NotNull(actualMin.TryGetGpuBuffer());
        Assert.NotNull(actualBuckets.TryGetGpuBuffer());
        Assert.Equal(expectedMax.GetDataArray(), actualMax.GetDataArray());
        Assert.Equal(expectedMin.GetDataArray(), actualMin.GetDataArray());
        Assert.Equal(expectedBuckets.GetDataArray(), actualBuckets.GetDataArray());
    }

    [SkippableTheory]
    [InlineData(1, 49152)]   // one vocabulary row: the B=1 decode argmax
    [InlineData(5, 4097)]
    [InlineData(3, 512)]     // the row-kernel threshold
    [InlineData(4, 511)]     // just below it: the one-thread-per-row kernel
    [InlineData(5, 513)]     // ragged: one past the threshold, two past a thread slice of 256
    [InlineData(10, 1000)]   // every row pattern twice
    [InlineData(4096, 16)]   // many narrow rows: one thread per row
    [InlineData(1500, 600)]  // many wide rows: one block per row
    public void ArgMaxArgMin_WideRows_MatchCpuScanExactly(int rows, int width)
    {
        SkipIfNoDirectGpu();
        var data = WideRowArgExtremeCases(rows, width);
        var values = new Tensor<float>(data, new[] { rows, width });
        IEngine cpu = new CpuEngine();
        IEngine gpu = Gpu;
        var backend = Gpu.GetBackend();
        long Launches() => backend is AiDotNet.Tensors.Engines.DirectGpu.IArgExtremeRowLaunchCounter counter
            ? counter.ArgExtremeRowLaunches
            : 0;
        long launches = Launches();
        bool savedThrowOnFallback = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            var gpuMax = gpu.TensorArgMax(values, 1);
            var gpuMin = gpu.TensorArgMin(values, 1);
            Assert.Equal(cpu.TensorArgMax(values, 1).GetDataArray(), gpuMax.GetDataArray());
            Assert.Equal(cpu.TensorArgMin(values, 1).GetDataArray(), gpuMin.GetDataArray());
            long expectedLaunches = width >= AiDotNet.Tensors.Engines.DirectGpu.ArgExtremeRows.MinWidth
                && backend is AiDotNet.Tensors.Engines.DirectGpu.IArgExtremeRowLaunchCounter ? 2 : 0;
            Assert.Equal(expectedLaunches, Launches() - launches);
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedThrowOnFallback;
        }
    }

    /// <summary>
    /// Rows for the arg-extreme scans: many exact ties, ties at the extreme in several work items' slices, NaNs (leading
    /// and later), infinities, signed zeros and subnormals. Shared with the Dawn-hosted WebGPU test.
    /// </summary>
    internal static float[] WideRowArgExtremeCases(int rows, int width)
    {
        var rng = new Random(rows * 7919 + width);
        var data = new float[rows * width];
        for (int i = 0; i < data.Length; i++) data[i] = (float)Math.Round(rng.NextDouble() * 8 - 4, 1); // many exact ties
        for (int r = 0; r < rows; r++)
        {
            int o = r * width;
            switch (r % 5)
            {
                case 0: // ties at the extreme: the first of them must win, from several threads' slices
                    data[o + width - 1] = 100f; data[o + 3] = 100f; data[o + width / 2] = 100f;
                    data[o + width - 2] = -100f; data[o + 5] = -100f;
                    break;
                case 1: // a later NaN is skipped; infinities are ordinary extremes
                    data[o + 1] = float.NaN; data[o + width - 1] = float.PositiveInfinity; data[o + 2] = float.NegativeInfinity;
                    break;
                case 2: // a leading NaN wins both
                    data[o] = float.NaN; data[o + 9] = 1e30f;
                    break;
                case 3: // signed zeros tie (same bit key 0): the first wins; subnormals still order exactly
                    for (int i = 0; i < width; i++) data[o + i] = i % 2 == 0 ? -1e-40f : -0f;
                    data[o + width - 1] = 0f; data[o + 6] = 1e-45f; data[o + width - 3] = 1e-45f;
                    break;
                default:
                    break;
            }
        }
        return data;
    }

    [SkippableTheory]
    [InlineData(512)]
    [InlineData(511)]
    public void ArgMaxArgMin_SignedZeroTies_KeepFirstIndex(int width)
    {
        SkipIfNoDirectGpu();
        var data = new float[2 * width];
        for (int i = 0; i < width; i++)
        {
            data[i] = i % 2 == 0 ? -0f : 0f;
            data[width + i] = i % 2 == 0 ? 0f : -0f;
        }
        var values = new Tensor<float>(data, new[] { 2, width });
        bool saved = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            IEngine gpu = Gpu;
            Assert.Equal(new[] { 0, 0 }, gpu.TensorArgMax(values, 1).GetDataArray());
            Assert.Equal(new[] { 0, 0 }, gpu.TensorArgMin(values, 1).GetDataArray());
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = saved;
        }
    }

    [SkippableFact]
    public void GenericEmbeddingForwardBackward_StayResidentAndMatchCpu()
    {
        SkipIfNoDirectGpu();
        var tableData = Enumerable.Range(0, 32).Select(i => (i - 11) * 0.125f).ToArray();
        var table = new Tensor<float>((float[])tableData.Clone(), new[] { 8, 4 });
        var indices = new Tensor<int>(new[] { 5, 1, 7, 0 }, new[] { 2, 2 });
        var gradient = new Tensor<float>(Enumerable.Range(0, 16).Select(i => (i + 1) * 0.25f).ToArray(),
            new[] { 2, 2, 4 });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expected = cpu.TensorEmbeddingLookup<float, int>(table, indices);
        var expectedGradient = cpu.TensorEmbeddingLookupBackward<float, int>(gradient, indices, 8, 4);
        var actual = gpu.TensorEmbeddingLookup<float, int>(table, indices);
        var actualGradient = gpu.TensorEmbeddingLookupBackward<float, int>(gradient, indices, 8, 4);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualGradient.DataVector));
        Assert.Equal(expected.GetDataArray(), actual.GetDataArray());
        Assert.Equal(expectedGradient.GetDataArray(), actualGradient.GetDataArray());
    }

    [SkippableFact]
    public void PitchShift_CompositionStaysResidentAndMatchesCpu()
    {
        SkipIfNoDirectGpu();
        var samples = Enumerable.Range(0, 256)
            .Select(i => MathF.Sin(2f * MathF.PI * i / 16f) + 0.25f * MathF.Cos(2f * MathF.PI * i / 7f))
            .ToArray();
        var waveform = new Tensor<float>(samples, new[] { samples.Length });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expected = cpu.PitchShift(waveform, 16_000, 3.0, nFft: 16, hopLength: 4);
        var actual = gpu.PitchShift(waveform, 16_000, 3.0, nFft: 16, hopLength: 4);

        Assert.NotNull(actual.TryGetGpuBuffer());
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var expectedData = expected.GetDataArray();
        var actualData = actual.GetDataArray();
        // The GPU sums each 513-tap resample window in float32 and the CPU in float64, so outputs near zero (where
        // the window's terms cancel) differ by float32 rounding, ~1e-7 absolute, which a purely relative bound
        // cannot absorb. Same absolute floor as the PitchShift op-parity case (1e-5); 0.5% relative elsewhere.
        for (int i = 0; i < expectedData.Length; i++)
            Assert.True(Math.Abs(expectedData[i] - actualData[i]) <= 1e-5f + 5e-3f * Math.Abs(expectedData[i]),
                $"PitchShift mismatch at {i}: CPU={expectedData[i]}, GPU={actualData[i]}");
    }

    [SkippableFact]
    public void GumbelSoftmax_SoftAndHardStayResidentAndRespectRowContract()
    {
        SkipIfNoDirectGpu();
        var logits = new Tensor<float>(Enumerable.Range(0, 15).Select(i => (i - 7) * 0.2f).ToArray(),
            new[] { 3, 5 });
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var soft = gpu.GumbelSoftmax(logits, temperature: 0.75, hard: false, axis: -1);
        var hard = gpu.GumbelSoftmax(logits, temperature: 0.75, hard: true, axis: -1);

        Assert.NotNull(soft.TryGetGpuBuffer());
        Assert.NotNull(hard.TryGetGpuBuffer());
        var softData = soft.GetDataArray();
        var hardData = hard.GetDataArray();
        for (int row = 0; row < 3; row++)
        {
            float softSum = 0f;
            float hardSum = 0f;
            for (int column = 0; column < 5; column++)
            {
                softSum += softData[row * 5 + column];
                hardSum += hardData[row * 5 + column];
                Assert.True(hardData[row * 5 + column] is 0f or 1f);
            }
            Assert.True(AreClose(1f, softSum, 1e-5f));
            Assert.Equal(1f, hardSum);
        }
    }

    [SkippableFact]
    public void PackedByteGatherScatter_StayResidentAndAreBitExact()
    {
        SkipIfNoDirectGpu();
        var packed = new Tensor<byte>(Enumerable.Range(0, 12).Select(i => (byte)(i * 17 + 3)).ToArray(),
            new[] { 2, 3, 2 });
        var indices = new Tensor<int>(new[] { 2, 0 }, new[] { 2 });
        var source = new Tensor<byte>(new byte[] { 250, 249, 240, 239, 230, 229, 220, 219 },
            new[] { 2, 2, 2 });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expectedGather = cpu.TensorGatherPacked(packed, indices, axis: 1, valuesPerByte: 2);
        var expectedScatter = cpu.TensorScatterPacked(packed, indices, source, axis: 1, valuesPerByte: 2);
        var actualGather = gpu.TensorGatherPacked(packed, indices, axis: 1, valuesPerByte: 2);
        var actualScatter = gpu.TensorScatterPacked(packed, indices, source, axis: 1, valuesPerByte: 2);

        Assert.NotNull(actualGather.TryGetGpuBuffer());
        Assert.NotNull(actualScatter.TryGetGpuBuffer());
        Assert.Equal(expectedGather.GetDataArray(), actualGather.GetDataArray());
        Assert.Equal(expectedScatter.GetDataArray(), actualScatter.GetDataArray());
    }

    [SkippableFact]
    public void ImportanceSampling_StaysResidentAndIsBitExactForBinaryCdf()
    {
        SkipIfNoDirectGpu();
        var tValues = new Tensor<float>(new float[]
        {
            0, 1, 2, 3,
            -2, -1, 0, 1
        }, new[] { 2, 4 });
        var weights = new Tensor<float>(new float[]
        {
            0, 0, 0, 0,
            1, 2, 1, 0
        }, new[] { 2, 4 });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expected = cpu.ImportanceSampling(tValues, weights, numFineSamples: 8);
        var actual = gpu.ImportanceSampling(tValues, weights, numFineSamples: 8);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector));
        Assert.Equal(new[] { 2, 8 }, actual.Shape.ToArray());
        Assert.Equal(expected.GetDataArray(), actual.GetDataArray());
    }

    [SkippableFact]
    public void BinCount_FromResidentSearchSortedStaysResidentAndIsBitExact()
    {
        SkipIfNoDirectGpu();
        var boundaries = new Tensor<float>(new float[] { -2, 0, 3, 8 }, new[] { 4 });
        var probes = new Tensor<float>(new float[] { -3, -2, -1, 0, 1, 2, 3, 7, 8, 9 },
            new[] { 10 });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expectedIndices = cpu.TensorSearchSorted(boundaries, probes, right: true);
        var expected = cpu.TensorBinCount(expectedIndices, minLength: 7);
        var residentIndices = gpu.TensorSearchSorted(boundaries, probes, right: true);
        var actual = gpu.TensorBinCount(residentIndices, minLength: 7);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
            residentIndices.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector));
        Assert.Equal(expected.GetDataArray(), actual.GetDataArray());
    }

    [SkippableFact]
    public void NmsAndBatchedNms_StayResidentAndAreBitExact()
    {
        SkipIfNoDirectGpu();
        var boxes = new Tensor<float>(new float[]
        {
            0, 0, 10, 10,
            1, 1, 11, 11,
            20, 20, 30, 30,
            21, 21, 31, 31,
            0, 0, 5, 5,
            2, 2, 12, 12
        }, new[] { 6, 4 });
        var scores = new Tensor<float>(new float[] { 0.9f, 0.8f, 0.95f, 0.7f, 0.6f, 0.85f },
            new[] { 6 });
        var classIds = new Tensor<int>(new[] { 0, 0, 1, 1, 0, 1 }, new[] { 6 });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expected = cpu.Nms(boxes, scores, 0.5);
        var expectedBatched = cpu.BatchedNms(boxes, scores, classIds, 0.5);
        var actual = gpu.Nms(boxes, scores, 0.5);
        var actualBatched = gpu.BatchedNms(boxes, scores, classIds, 0.5);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
            actualBatched.DataVector));
        Assert.Equal(expected.GetDataArray(), actual.GetDataArray());
        Assert.Equal(expectedBatched.GetDataArray(), actualBatched.GetDataArray());
    }

    [SkippableFact]
    public void GenerateSpiralIndices_StaysResidentAndIsBitExact()
    {
        SkipIfNoDirectGpu();
        var vertices = new Tensor<float>(new float[]
        {
             0,  0, 0,
             1,  0, 0,
             0,  1, 0,
            -1,  0, 0,
             0, -1, 0
        }, new[] { 5, 3 });
        var faces = new Tensor<int>(new[]
        {
            0, 1, 2,
            0, 2, 3,
            0, 3, 4,
            0, 4, 1
        }, new[] { 4, 3 });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expected = cpu.GenerateSpiralIndices(vertices, faces, spiralLength: 4);
        var actual = gpu.GenerateSpiralIndices(vertices, faces, spiralLength: 4);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector));
        Assert.Equal(expected.GetDataArray(), actual.GetDataArray());
    }

    [SkippableFact]
    public void NativeComplexFftNd_RoundTripKeepsSplitComplexResultResident()
    {
        SkipIfNoDirectGpu();
        var values = Enumerable.Range(0, 4 * 3 * 8)
            .Select(i => DeterministicValue(i + 1))
            .ToArray();
        var input = new Tensor<float>(values, new[] { 4, 3, 8 });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expectedSpectrum = cpu.NativeComplexFFTND(input, new[] { 0, 2 });
        var spectrum = gpu.NativeComplexFFTND(input, new[] { 0, 2 });
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
            spectrum.DataVector));

        // The inverse must consume both complex planes directly from the resident
        // buffer. If it decomposes through Complex<T> on the host, this pending
        // registration is cleared before the assertion below.
        var recovered = gpu.NativeComplexIFFTNDReal(spectrum, new[] { 0, 2 });
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
            spectrum.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
            recovered.DataVector));

        var expected = expectedSpectrum.GetDataArray();
        var actual = spectrum.GetDataArray();
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(AreClose(expected[i].Real, actual[i].Real, 2e-4f),
                $"FFT real mismatch at {i}: expected {expected[i].Real}, actual {actual[i].Real}");
            Assert.True(AreClose(expected[i].Imaginary, actual[i].Imaginary, 2e-4f),
                $"FFT imaginary mismatch at {i}: expected {expected[i].Imaginary}, actual {actual[i].Imaginary}");
        }

        var roundTrip = recovered.GetDataArray();
        for (int i = 0; i < values.Length; i++)
            Assert.True(AreClose(values[i], roundTrip[i], 2e-4f),
                $"IFFT round-trip mismatch at {i}: expected {values[i]}, actual {roundTrip[i]}");
    }

    [SkippableFact]
    public void NativeComplexOperatorChain_ConsumesAndProducesResidentSplitPlanes()
    {
        SkipIfNoDirectGpu();
        var values = Enumerable.Range(0, 16)
            .Select(i => DeterministicValue(i + 101))
            .ToArray();
        var input = new Tensor<float>(values, new[] { 16 });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var cpuSpectrum = cpu.NativeComplexFFT(input);
        var cpuScaled = cpu.NativeComplexScale(cpuSpectrum, 0.25f);
        var cpuConjugate = cpu.NativeComplexConjugate(cpuSpectrum);
        var expected = cpu.NativeComplexMagnitude(cpu.NativeComplexAdd(cpuScaled, cpuConjugate));

        var spectrum = gpu.NativeComplexFFT(input);
        var scaled = gpu.NativeComplexScale(spectrum, 0.25f);
        var conjugate = gpu.NativeComplexConjugate(spectrum);
        var sum = gpu.NativeComplexAdd(scaled, conjugate);
        var actual = gpu.NativeComplexMagnitude(sum);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(spectrum.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(scaled.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(conjugate.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(sum.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector));

        var expectedValues = expected.GetDataArray();
        var actualValues = actual.GetDataArray();
        for (int i = 0; i < expectedValues.Length; i++)
            Assert.True(AreClose(expectedValues[i], actualValues[i], 2e-4f),
                $"Complex chain mismatch at {i}: expected {expectedValues[i]}, actual {actualValues[i]}");
    }

    [SkippableFact]
    public void StftIstft_RoundTripConsumesResidentSpectrogram()
    {
        SkipIfNoDirectGpu();
        const int nFft = 16;
        const int hopLength = 4;
        var values = Enumerable.Range(0, 2 * 48)
            .Select(i => DeterministicValue(i + 301))
            .ToArray();
        var input = new Tensor<float>(values, new[] { 2, 48 });
        var windowValues = Enumerable.Range(0, nFft)
            .Select(i => 0.5f - 0.5f * MathF.Cos(2f * MathF.PI * i / nFft))
            .ToArray();
        var window = new Tensor<float>(windowValues, new[] { nFft });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        cpu.STFT(input, nFft, hopLength, window, center: true, out var expectedMagnitude, out var expectedPhase);
        ((IEngine)gpu).STFT(input, nFft, hopLength, window, center: true, out var magnitude, out var phase);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(magnitude.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(phase.DataVector));

        var expectedOutput = cpu.ISTFT(expectedMagnitude, expectedPhase, nFft, hopLength, window, center: true);
        var output = ((IEngine)gpu).ISTFT(magnitude, phase, nFft, hopLength, window, center: true);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(magnitude.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(phase.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(output.DataVector));
        Assert.Equal(expectedOutput.Shape.ToArray(), output.Shape.ToArray());

        var expected = expectedOutput.GetDataArray();
        var actual = output.GetDataArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(AreClose(expected[i], actual[i], 5e-4f),
                $"STFT/ISTFT mismatch at {i}: expected {expected[i]}, actual {actual[i]}");
    }

    [SkippableFact]
    public void MelSpectrogram_ProducesResidentCpuParityResult()
    {
        SkipIfNoDirectGpu();
        const int nFft = 16;
        const int hopLength = 8;
        const int nMels = 8;
        var input = new Tensor<float>(Enumerable.Range(0, 128)
            .Select(i => DeterministicValue(i + 501)).ToArray(), new[] { 1, 128 });
        var window = new Tensor<float>(Enumerable.Range(0, nFft)
            .Select(i => 0.5f - 0.5f * MathF.Cos(2f * MathF.PI * i / nFft)).ToArray(), new[] { nFft });
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var expected = cpu.MelSpectrogram(input, 16000, nFft, hopLength, nMels, 0f, 8000f, window, true);
        var actual = ((IEngine)gpu).MelSpectrogram(input, 16000, nFft, hopLength, nMels, 0f, 8000f, window, true);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector));
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var expectedValues = expected.GetDataArray();
        var actualValues = actual.GetDataArray();
        for (int i = 0; i < expectedValues.Length; i++)
            Assert.True(AreClose(expectedValues[i], actualValues[i], 2e-3f),
                $"Mel spectrogram mismatch at {i}: expected {expectedValues[i]}, actual {actualValues[i]}");
    }

    [SkippableFact]
    public void SplitPlaneFftApis_KeepBatched1DAnd2DOutputsResident()
    {
        SkipIfNoDirectGpu();
        IEngine cpu = new CpuEngine();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;

        var real1D = new Tensor<float>(Enumerable.Range(0, 3 * 8)
            .Select(i => DeterministicValue(i + 701)).ToArray(), new[] { 3, 8 });
        var imag1D = new Tensor<float>(Enumerable.Range(0, 3 * 8)
            .Select(i => DeterministicValue(i + 801)).ToArray(), new[] { 3, 8 });
        cpu.FFT(real1D, imag1D, out var expectedReal1D, out var expectedImag1D);
        ((IEngine)gpu).FFT(real1D, imag1D, out var actualReal1D, out var actualImag1D);
        ((IEngine)gpu).IFFT(actualReal1D, actualImag1D, out var recoveredReal1D, out var recoveredImag1D);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualReal1D.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualImag1D.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(recoveredReal1D.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(recoveredImag1D.DataVector));
        AssertFftPlaneClose(expectedReal1D, actualReal1D, "batched FFT real");
        AssertFftPlaneClose(expectedImag1D, actualImag1D, "batched FFT imaginary");
        AssertFftPlaneClose(real1D, recoveredReal1D, "batched IFFT real");
        AssertFftPlaneClose(imag1D, recoveredImag1D, "batched IFFT imaginary");

        var real2D = new Tensor<float>(Enumerable.Range(0, 2 * 4 * 4)
            .Select(i => DeterministicValue(i + 901)).ToArray(), new[] { 2, 4, 4 });
        var imag2D = new Tensor<float>(Enumerable.Range(0, 2 * 4 * 4)
            .Select(i => DeterministicValue(i + 1001)).ToArray(), new[] { 2, 4, 4 });
        cpu.FFT2D(real2D, imag2D, out var expectedReal2D, out var expectedImag2D);
        ((IEngine)gpu).FFT2D(real2D, imag2D, out var actualReal2D, out var actualImag2D);
        ((IEngine)gpu).IFFT2D(actualReal2D, actualImag2D, out var recoveredReal2D, out var recoveredImag2D);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualReal2D.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actualImag2D.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(recoveredReal2D.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(recoveredImag2D.DataVector));
        AssertFftPlaneClose(expectedReal2D, actualReal2D, "batched FFT2D real");
        AssertFftPlaneClose(expectedImag2D, actualImag2D, "batched FFT2D imaginary");
        AssertFftPlaneClose(real2D, recoveredReal2D, "batched IFFT2D real");
        AssertFftPlaneClose(imag2D, recoveredImag2D, "batched IFFT2D imaginary");
    }

    private static void AssertFftPlaneClose(Tensor<float> expected, Tensor<float> actual, string operation)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var expectedValues = expected.GetDataArray();
        var actualValues = actual.GetDataArray();
        for (int i = 0; i < expectedValues.Length; i++)
            Assert.True(AreClose(expectedValues[i], actualValues[i], 2e-4f),
                $"{operation} mismatch at {i}: expected {expectedValues[i]}, actual {actualValues[i]}");
    }

    [SkippableFact]
    public void GriffinLim_IterationsRemainResidentAndDeterministic()
    {
        SkipIfNoDirectGpu();
        const int nFft = 8;
        const int hopLength = 2;
        var input = new Tensor<float>(Enumerable.Range(0, 32)
            .Select(i => DeterministicValue(i + 1101)).ToArray(), new[] { 32 });
        var window = new Tensor<float>(Enumerable.Range(0, nFft)
            .Select(i => 0.5f - 0.5f * MathF.Cos(2f * MathF.PI * i / nFft)).ToArray(), new[] { nFft });
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;
        ((IEngine)gpu).STFT(input, nFft, hopLength, window, center: true, out var magnitude, out _);

        var first = ((IEngine)gpu).GriffinLim(magnitude, nFft, hopLength, window,
            iterations: 2, momentum: 0.5, length: null);
        var second = ((IEngine)gpu).GriffinLim(magnitude, nFft, hopLength, window,
            iterations: 2, momentum: 0.5, length: null);

        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(magnitude.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(first.DataVector));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(second.DataVector));
        var firstValues = first.GetDataArray();
        var secondValues = second.GetDataArray();
        Assert.Equal(firstValues, secondValues);
        Assert.All(firstValues, value => Assert.True(!float.IsNaN(value) && !float.IsInfinity(value)));
    }

    [SkippableFact]
    public void FusedBiasDropout_KeepsOutputAndMaskResident()
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var source = new Tensor<float>(new[] { -2f, -1f, 0f, 1f, 2f, 3f }, new[] { 2, 3 });
        var biasSource = new Tensor<float>(new[] { 0.5f, -1.5f, 2f }, new[] { 3 });
        var input = gpu.TensorAddScalar(source, 0f);
        var bias = gpu.TensorAddScalar(biasSource, 0f);

        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        try
        {
            var inference = gpu.FusedBiasDropout(input, bias, 0.25, training: false,
                out var inferenceMask);
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(input.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(bias.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(inference.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(inferenceMask.DataVector));
            Assert.Equal(new[] { -1.5f, -2.5f, 2f, 1.5f, 0.5f, 5f }, inference.GetDataArray());
            Assert.All(inferenceMask.GetDataArray(), value => Assert.Equal(1f, value));

            var training = gpu.FusedBiasDropout(input, bias, 0.25, training: true,
                out var trainingMask);
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(training.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(trainingMask.DataVector));

            float[] biased = { -1.5f, -2.5f, 2f, 1.5f, 0.5f, 5f };
            float scale = 1f / 0.75f;
            var values = training.GetDataArray();
            var maskValues = trainingMask.GetDataArray();
            for (int i = 0; i < values.Length; i++)
            {
                Assert.True(maskValues[i] == 0f || maskValues[i] == scale,
                    $"Unexpected mask[{i}]={maskValues[i]:R}; expected 0 or {scale:R}.");
                Assert.Equal(maskValues[i] == 0f ? 0f : biased[i] * scale, values[i]);
            }
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = false;
        }
    }

    [SkippableFact]
    public void InterleavedFft_DeinterleaveTransformAndReassemblyStayResident()
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var data = new float[32];
        for (int i = 0; i < data.Length / 2; i++)
        {
            data[2 * i] = DeterministicValue(i + 301);
            data[2 * i + 1] = DeterministicValue(i + 701);
        }
        var input = new Tensor<float>(data, new[] { 2, 16 });

        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        try
        {
            var spectrum = gpu.TryBackendFft(input, inverse: false);
            Assert.NotNull(spectrum);
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                spectrum!.DataVector));

            var recovered = gpu.TryBackendFft(spectrum, inverse: true);
            Assert.NotNull(recovered);
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                spectrum.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                recovered!.DataVector));

            var actual = recovered.GetDataArray();
            for (int i = 0; i < data.Length; i++)
                Assert.True(AreClose(data[i], actual[i], 2e-5f),
                    $"Interleaved FFT round-trip mismatch at {i}: expected {data[i]}, got {actual[i]}.");
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = false;
        }
    }

    [SkippableFact]
    public void AdvancedFusedKernels_WriteResidentDestinationTensors()
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var input = new Tensor<float>(new[] { 1f, -2f, 0.5f, 3f, -1f, 2f }, new[] { 2, 3 });
        var baseOutput = new Tensor<float>(new[] { 0.25f, -0.5f, 1f, 2f }, new[] { 2, 2 });
        var loraA = new Tensor<float>(new[] { 0.5f, -1f, 2f }, new[] { 3, 1 });
        var loraB = new Tensor<float>(new[] { 1.5f, -0.25f }, new[] { 1, 2 });
        var expectedLora = new Tensor<float>(new[] { 2, 2 });
        AiDotNet.Tensors.Helpers.CpuFusedOperations.FusedLoRAForward(
            input, baseOutput, loraA, loraB, 0.75f, expectedLora);

        var epsilon = new Tensor<float>(new[] { -0.5f, 0.25f, 1f, -1.5f, 0.75f, 0.1f }, new[] { 2, 3 });
        var expectedDdim = new Tensor<float>(new[] { 2, 3 });
        AiDotNet.Tensors.Helpers.CpuFusedOperations.FusedDDIMStep(
            input, epsilon, 0.64f, 0.81f, expectedDdim);

        int[] rowOffsets = { 0, 2, 3 };
        int[] columnIndices = { 0, 2, 1 };
        var sparseValues = new Tensor<float>(new[] { 1f, -0.5f, 2f }, new[] { 3 });
        var sparseBias = new Tensor<float>(new[] { 0.1f, -0.2f }, new[] { 2 });
        var expectedSparse = new Tensor<float>(new[] { 2, 2 });
        AiDotNet.Tensors.Helpers.CpuFusedOperations.FusedSparseLinear(
            input, rowOffsets, columnIndices, sparseValues, sparseBias,
            FusedActivationType.None, expectedSparse);

        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        try
        {
            var actualLora = gpu.FusedLoRAForward(input, baseOutput, loraA, loraB, 0.75f);
            var actualDdim = gpu.FusedDDIMStep(input, epsilon, 0.64f, 0.81f);
            var actualSparse = gpu.FusedSparseLinear(input, rowOffsets, columnIndices,
                sparseValues, sparseBias, FusedActivationType.None);

            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                actualLora.GetBackingArrayForCacheLookupUnsafe()!));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                actualDdim.GetBackingArrayForCacheLookupUnsafe()!));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                actualSparse.GetBackingArrayForCacheLookupUnsafe()!));
            AssertTensorClose(expectedLora, actualLora, "fused LoRA");
            AssertTensorClose(expectedDdim, actualDdim, "fused DDIM");
            AssertTensorClose(expectedSparse, actualSparse, "fused sparse linear");
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = false;
        }
    }

    [SkippableFact]
    public void TensorIsIn_SortAndLookupStayResident()
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var elementsSource = new Tensor<float>(
            new[] { 1f, 2f, 3f, 4f, 5f, 6f }, new[] { 2, 3 });
        var testSource = new Tensor<float>(
            new[] { 5f, 2f, 9f, 4f }, new[] { 4 });
        var elements = gpu.TensorAddScalar(elementsSource, 0f);
        var testElements = gpu.TensorAddScalar(testSource, 0f);

        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        try
        {
            var selected = gpu.TensorIsIn(elements, testElements);
            var inverted = gpu.TensorIsIn(elements, testElements, invert: true);

            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                elements.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                testElements.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                selected.GetBackingArrayForCacheLookupUnsafe()!));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                inverted.GetBackingArrayForCacheLookupUnsafe()!));
            Assert.Equal(new[] { false, true, false, true, true, false },
                selected.GetDataArray().Select(value => (bool)value).ToArray());
            Assert.Equal(new[] { true, false, true, false, false, true },
                inverted.GetDataArray().Select(value => (bool)value).ToArray());
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = false;
        }
    }

    [SkippableFact]
    public void TensorMaskedSelect_ResidentMaskCompactsOnDevice()
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var values = gpu.TensorAddScalar(new Tensor<float>(
            new[] { -3f, -2f, -1f, 0f, 1f, 2f }, new[] { 2, 3 }), 0f);
        var maskValues = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 1f, 0f, 1f, 0f, 0f, 1f }, new[] { 2, 3 }), 0f);
        var mask = gpu.TensorEqScalar(maskValues, 1f);

        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        try
        {
            var selected = gpu.TensorMaskedSelect(values, mask);

            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                values.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                mask.GetBackingArrayForCacheLookupUnsafe()!));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                selected.DataVector));
            Assert.Equal(new[] { -3f, -1f, 2f }, selected.GetDataArray());
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = false;
        }
    }

    [SkippableFact]
    public void TensorMode_ReducesResidentInputWithCpuTieSemantics()
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var cpu = new CpuEngine();
        var source = new Tensor<float>(
            new[] { float.NaN, 3f, 2f, 3f, 2f, -1f }, new[] { 2, 3 });
        var input = gpu.TensorAddScalar(source, 0f);
        var expected = cpu.TensorMode(source);

        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        try
        {
            var actual = gpu.TensorMode(input);

            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                input.DataVector));
            Assert.Equal(expected.Count, actual.Count);
            Assert.Equal(expected.Value, actual.Value);
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = false;
        }
    }

    [SkippableFact]
    public void ResidentIndices_WriteOperationsStayOnDeviceAndPreserveOrdering()
    {
        SkipIfNoDirectGpu();
        var gpu = Gpu;
        var sortInput = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 30f, 10f, 40f, 20f }, new[] { 4 }), 0f);
        var (_, indices) = gpu.TensorSort(sortInput);
        var destination = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f }, new[] { 4, 2 }), 0f);
        var source = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 10f, 11f, 20f, 21f, 30f, 31f, 40f, 41f }, new[] { 4, 2 }), 0f);
        var flatDestination = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 0f, 1f, 2f, 3f }, new[] { 4 }), 0f);
        var flatSource = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 10f, 20f, 30f, 40f }, new[] { 4 }), 0f);
        var maskValues = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 1f, 0f, 1f, 0f, 1f, 0f }, new[] { 2, 3 }), 0f);
        var mask = gpu.TensorEqScalar(maskValues, 1f);
        var maskedDestination = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 0f, 1f, 2f, 3f, 4f, 5f }, new[] { 2, 3 }), 0f);
        var maskedSource = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 10f, 20f, 30f, 40f }, new[] { 4 }), 0f);
        var (_, rowIndices) = gpu.TensorSort(gpu.TensorAddScalar(new Tensor<float>(
            new[] { 1f, 2f, 0f }, new[] { 3 }), 0f));
        var (_, columnIndices) = gpu.TensorSort(gpu.TensorAddScalar(new Tensor<float>(
            new[] { 2f, 0f, 1f }, new[] { 3 }), 0f));
        var indexPutDestination = gpu.TensorAddScalar(new Tensor<float>(
            Enumerable.Range(0, 12).Select(value => (float)value).ToArray(), new[] { 3, 4 }), 0f);
        var indexPutSource = gpu.TensorAddScalar(new Tensor<float>(
            new[] { 90f, 80f, 70f }, new[] { 3 }), 0f);

        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        try
        {
            IEngine engine = gpu;
            var copied = gpu.TensorIndexCopy(destination, 0, indices, source);
            var filled = gpu.TensorIndexFill(destination, 0, indices, 9f);
            var put = gpu.TensorPut(flatDestination, indices, flatSource);
            var taken = gpu.TensorTake(flatSource, indices);
            var selected = gpu.TensorIndexSelect(destination, indices, 0);
            var gathered = engine.Gather(destination, indices, 0);
            var tensorGathered = gpu.TensorGather(destination, indices, 0);
            var scatterValues = gpu.TensorAddScalar(new Tensor<float>(
                new[] { 10f, 11f, 20f, 21f, 30f, 31f, 40f, 41f }, new[] { 4, 2 }), 0f);
            var scatter = engine.Scatter(destination, indices, scatterValues, 0);
            var rowScatterIndices = engine.Reshape(indices, new[] { 2, 2 });
            var rowScatter = engine.TensorScatter(
                engine.Reshape(destination, new[] { 2, 4 }), rowScatterIndices,
                new Tensor<float>(new[] { 100f, 101f, 102f, 103f }, new[] { 2, 2 }), 1);
            var scatterAdd = engine.ScatterAdd(source, indices, 0, 5);
            var scatterMax = engine.ScatterMax(source, indices, out var scatterArgmax, 0, 5);
            var scatterMean = gpu.ScatterMean(source, indices, out var scatterMeanCounts, 0, 5);
            var scatterSoftmax = engine.ScatterSoftmax(source, indices, 0, 5);
            var scatterGradOutput = gpu.TensorAddScalar(new Tensor<float>(
                Enumerable.Range(0, 10).Select(value => (float)value).ToArray(),
                new[] { 5, 2 }), 0f);
            var scatterAddGradient = engine.ScatterAddBackward(
                scatterGradOutput, indices, new[] { 4, 2 }, 0);
            var scatterMeanGradient = engine.ScatterMeanBackward(
                scatterGradOutput, indices, scatterMeanCounts!, new[] { 4, 2 }, 0);
            var scatterMaxGradient = engine.ScatterMaxBackward(
                scatterGradOutput, scatterArgmax!, new[] { 4, 2 }, 0);
            var scatterSoftmaxGradient = engine.ScatterSoftmaxBackward(
                source, scatterSoftmax, indices, 0);
            var scattered = gpu.TensorMaskedScatter(maskedDestination, mask, maskedSource);
            var maskedFilled = gpu.TensorMaskedFill(maskedDestination, mask, 99f);
            var indexPut = gpu.TensorIndexPut(indexPutDestination,
                new[] { rowIndices, columnIndices }, indexPutSource);
            var indexAdded = gpu.TensorIndexAdd(
                new Tensor<float>(new[] { 0f, 1f, 2f, 3f, 4f, 5f }, new[] { 3, 2 }),
                0, rowIndices,
                new Tensor<float>(new[] { 10f, 11f, 20f, 21f, 30f, 31f }, new[] { 3, 2 }));
            var packed = new Tensor<byte>(Enumerable.Range(0, 8).Select(value => (byte)value).ToArray(),
                new[] { 1, 4, 2 });
            var packedSource = new Tensor<byte>(
                new byte[] { 100, 101, 110, 111, 120, 121, 130, 131 }, new[] { 1, 4, 2 });
            var packedGather = engine.TensorGatherPacked(packed, indices, 1, valuesPerByte: 2);
            var packedScatter = engine.TensorScatterPacked(
                packed, indices, packedSource, 1, valuesPerByte: 2);
            var embeddingTable = gpu.TensorAddScalar(new Tensor<float>(new[]
            {
                0f, 1f,
                10f, 11f,
                20f, 21f,
                30f, 31f,
                40f, 41f,
            }, new[] { 5, 2 }), 0f);
            var embedded = ((IEngine)gpu).Embedding(indices, embeddingTable);
            var interfaceEmbedded = engine.Embedding(indices, embeddingTable);

            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                indices.GetBackingArrayForCacheLookupUnsafe()!));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                rowIndices.GetBackingArrayForCacheLookupUnsafe()!));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                columnIndices.GetBackingArrayForCacheLookupUnsafe()!));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                mask.GetBackingArrayForCacheLookupUnsafe()!));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(copied.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(filled.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(put.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(taken.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(selected.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(gathered.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(tensorGathered.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(scatter.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(rowScatter.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(scatterAdd.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(scatterMax.DataVector));
            Assert.NotNull(scatterArgmax);
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                scatterArgmax!.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(scatterMean.DataVector));
            Assert.NotNull(scatterMeanCounts);
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                scatterMeanCounts!.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                scatterAddGradient.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                scatterMeanGradient.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                scatterMaxGradient.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                scatterSoftmaxGradient.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(scattered.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(maskedFilled.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(indexPut.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(indexAdded.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(packedGather.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(packedScatter.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(embedded.DataVector));
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                interfaceEmbedded.DataVector));

            Assert.Equal(new[] { 30f, 31f, 10f, 11f, 40f, 41f, 20f, 21f }, copied.GetDataArray());
            Assert.Equal(Enumerable.Repeat(9f, 8).ToArray(), filled.GetDataArray());
            Assert.Equal(new[] { 30f, 10f, 40f, 20f }, put.GetDataArray());
            Assert.Equal(new[] { 20f, 40f, 10f, 30f }, taken.GetDataArray());
            Assert.Equal(new[] { 2f, 3f, 6f, 7f, 0f, 1f, 4f, 5f }, selected.GetDataArray());
            Assert.Equal(selected.GetDataArray(), gathered.GetDataArray());
            Assert.Equal(selected.GetDataArray(), tensorGathered.GetDataArray());
            Assert.Equal(new[] { 30f, 31f, 10f, 11f, 40f, 41f, 20f, 21f },
                scatter.GetDataArray());
            Assert.Equal(new[] { 0f, 100f, 2f, 101f, 102f, 5f, 103f, 7f },
                rowScatter.GetDataArray());
            Assert.Equal(new[]
            {
                30f, 31f, 10f, 11f, 40f, 41f, 20f, 21f, 0f, 0f
            }, scatterAdd.GetDataArray());
            Assert.Equal(new[]
            {
                30f, 31f, 10f, 11f, 40f, 41f, 20f, 21f,
                float.NegativeInfinity, float.NegativeInfinity
            }, scatterMax.GetDataArray());
            Assert.Equal(new[] { 2, 2, 0, 0, 3, 3, 1, 1, -1, -1 },
                scatterArgmax.GetDataArray());
            Assert.Equal(new[]
            {
                30f, 31f, 10f, 11f, 40f, 41f, 20f, 21f, 0f, 0f
            }, scatterMean.GetDataArray());
            Assert.Equal(new[] { 1, 1, 1, 1, 0 }, scatterMeanCounts.GetDataArray());
            var expectedScatterGradient = new[] { 2f, 3f, 6f, 7f, 0f, 1f, 4f, 5f };
            Assert.Equal(expectedScatterGradient, scatterAddGradient.GetDataArray());
            Assert.Equal(expectedScatterGradient, scatterMeanGradient.GetDataArray());
            Assert.Equal(expectedScatterGradient, scatterMaxGradient.GetDataArray());
            Assert.Equal(new float[8], scatterSoftmaxGradient.GetDataArray());
            Assert.Equal(new[] { 10f, 1f, 20f, 3f, 30f, 5f }, scattered.GetDataArray());
            Assert.Equal(new[] { 99f, 1f, 99f, 3f, 99f, 5f }, maskedFilled.GetDataArray());
            Assert.Equal(new[] { 0f, 1f, 80f, 3f, 70f, 5f, 6f, 7f, 8f, 90f, 10f, 11f },
                indexPut.GetDataArray());
            Assert.Equal(new[] { 20f, 22f, 32f, 34f, 14f, 16f }, indexAdded.GetDataArray());
            Assert.Equal(new byte[] { 2, 3, 6, 7, 0, 1, 4, 5 }, packedGather.GetDataArray());
            Assert.Equal(new byte[] { 120, 121, 100, 101, 130, 131, 110, 111 },
                packedScatter.GetDataArray());
            Assert.Equal(new[] { 10f, 11f, 30f, 31f, 0f, 1f, 20f, 21f },
                embedded.GetDataArray());
            Assert.Equal(embedded.GetDataArray(), interfaceEmbedded.GetDataArray());

            var repeated = new Tensor<int>(new[] { 2, 0, 2 }, new[] { 3 });
            var duplicatePut = gpu.TensorPut(
                new Tensor<float>(new[] { 0f, 1f, 2f }, new[] { 3 }), repeated,
                new Tensor<float>(new[] { 10f, 20f, 30f }, new[] { 3 }));
            var duplicateCopy = gpu.TensorIndexCopy(
                new Tensor<float>(new[] { 0f, 1f, 2f, 3f, 4f, 5f }, new[] { 3, 2 }), 0, repeated,
                new Tensor<float>(new[] { 10f, 11f, 20f, 21f, 30f, 31f }, new[] { 3, 2 }));
            var duplicateAdd = gpu.TensorIndexAdd(
                new Tensor<float>(new[] { 0f, 1f, 2f, 3f, 4f, 5f }, new[] { 3, 2 }), 0, repeated,
                new Tensor<float>(new[] { 10f, 11f, 20f, 21f, 30f, 31f }, new[] { 3, 2 }));
            var tieMax = engine.ScatterMax(
                new Tensor<float>(new[] { 5f, 7f, 5f, 9f, float.NegativeInfinity, 4f },
                    new[] { 3, 2 }),
                new Tensor<int>(new[] { 0, 0, 1 }, new[] { 3 }), out var tieArgmax, 0, 2);
            Assert.Equal(new[] { 20f, 1f, 30f }, duplicatePut.GetDataArray());
            Assert.Equal(new[] { 20f, 21f, 2f, 3f, 30f, 31f }, duplicateCopy.GetDataArray());
            Assert.Equal(new[] { 20f, 22f, 2f, 3f, 44f, 47f }, duplicateAdd.GetDataArray());
            Assert.Equal(new[] { 5f, 9f, float.NegativeInfinity, 4f }, tieMax.GetDataArray());
            Assert.NotNull(tieArgmax);
            Assert.Equal(new[] { 0, 1, -1, 2 }, tieArgmax!.GetDataArray());
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = false;
        }
    }

    [SkippableFact]
    public void GraphAttention_BatchedResidentEdgesHaveNoInternalReadbacksAndMatchCpu()
    {
        SkipIfNoDirectGpu();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;
        IEngine cpu = new CpuEngine();
        var (_, sourceIndices) = gpuEngine.TensorSort(gpuEngine.TensorAddScalar(
            new Tensor<float>(new[] { 30f, 10f, 40f, 20f }, new[] { 4 }), 0f));
        var (_, targetIndices) = gpuEngine.TensorSort(gpuEngine.TensorAddScalar(
            new Tensor<float>(new[] { 20f, 30f, 10f, 40f }, new[] { 4 }), 0f));
        var nodes = new Tensor<float>(Enumerable.Range(0, 24)
            .Select(value => (value - 11) * 0.125f).ToArray(), new[] { 2, 4, 3 });
        var sourceWeights = new Tensor<float>(new[] { 0.25f, -0.5f, 0.75f }, new[] { 3 });
        var targetWeights = new Tensor<float>(new[] { -0.4f, 0.2f, 0.6f }, new[] { 3 });

        GpuLaunchProbe.Reset();
        var actual = gpu.GraphAttention(nodes, sourceIndices, targetIndices,
            sourceWeights, targetWeights, 0.2, out var actualCoefficients);

        Assert.Equal(0, GpuLaunchProbe.Readbacks);
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
            sourceIndices.GetBackingArrayForCacheLookupUnsafe()!));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
            targetIndices.GetBackingArrayForCacheLookupUnsafe()!));
        var actualBacking = actual.GetBackingArrayForCacheLookupUnsafe();
        var coefficientBacking = actualCoefficients.GetBackingArrayForCacheLookupUnsafe();
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector)
            || (actualBacking is not null &&
                AiDotNet.Tensors.Helpers.HostSync.IsPending(actualBacking)));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                actualCoefficients.DataVector)
            || (coefficientBacking is not null &&
                AiDotNet.Tensors.Helpers.HostSync.IsPending(coefficientBacking)));

        var expected = cpu.GraphAttention(nodes,
            new Tensor<int>(new[] { 1, 3, 0, 2 }, new[] { 4 }),
            new Tensor<int>(new[] { 2, 0, 1, 3 }, new[] { 4 }),
            sourceWeights, targetWeights, 0.2, out var expectedCoefficients);
        var expectedData = expected.GetDataArray();
        var actualData = actual.GetDataArray();
        for (int i = 0; i < expectedData.Length; i++)
            Assert.True(AreCloseRelative(expectedData[i], actualData[i], 1e-4f),
                $"GraphAttention mismatch at {i}: CPU={expectedData[i]}, GPU={actualData[i]}");
        var expectedCoefficientData = expectedCoefficients.GetDataArray();
        var actualCoefficientData = actualCoefficients.GetDataArray();
        for (int i = 0; i < expectedCoefficientData.Length; i++)
            Assert.True(AreCloseRelative(expectedCoefficientData[i], actualCoefficientData[i], 1e-4f),
                $"GraphAttention coefficient mismatch at {i}: CPU={expectedCoefficientData[i]}, GPU={actualCoefficientData[i]}");
    }

    [SkippableFact]
    public void UniformMeshLaplacian_ResidentFacesHaveNoInternalReadbacksAndMatchCpuExactly()
    {
        SkipIfNoDirectGpu();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;
        IEngine cpu = new CpuEngine();
        var boundaries = new Tensor<float>(new[] { 0f, 1f, 2f, 3f }, new[] { 4 });
        var faceValues = new Tensor<float>(new[] { 0f, 1f, 2f, 0f, 2f, 3f }, new[] { 6 });
        var residentFaceData = gpu.TensorSearchSorted(boundaries, faceValues, right: false);
        var residentFaces = gpu.Reshape(residentFaceData, new[] { 2, 3 });
        var hostFaces = new Tensor<int>(new[] { 0, 1, 2, 0, 2, 3 }, new[] { 2, 3 });
        var vertices = new Tensor<float>(new[]
        {
            0f, 0f, 0f,
            1f, 0f, 0f,
            1f, 1f, 0f,
            0f, 1f, 0f,
        }, new[] { 4, 3 });

        GpuLaunchProbe.Reset();
        var actual = gpu.ComputeMeshLaplacian(
            vertices, residentFaces, LaplacianType.Uniform);

        Assert.Equal(0, GpuLaunchProbe.Readbacks);
        var faceBacking = residentFaces.GetBackingArrayForCacheLookupUnsafe();
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                residentFaces.DataVector)
            || (faceBacking is not null &&
                AiDotNet.Tensors.Helpers.HostSync.IsPending(faceBacking)));
        Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(actual.DataVector));

        var expected = cpu.ComputeMeshLaplacian(vertices, hostFaces, LaplacianType.Uniform);
        Assert.Equal(expected.GetDataArray(), actual.GetDataArray());
    }

    [SkippableFact]
    public void StandaloneNormalizationGpu_ResidentStateHasNoInternalReadbacksAndMatchesCpu()
    {
        SkipIfNoDirectGpu();
        var gpuEngine = Gpu;
        IEngine gpu = gpuEngine;
        IEngine cpu = new CpuEngine();

        var input = new Tensor<float>(new[]
        {
            -2f, -1f, 0f, 1f,
            2f, 3f, 4f, 5f,
        }, new[] { 2, 4 });
        var gamma = new Tensor<float>(new[] { 0.5f, 1f, 1.5f, 2f }, new[] { 4 });
        var beta = new Tensor<float>(new[] { -1f, 0f, 1f, 2f }, new[] { 4 });
        var gradOutput = new Tensor<float>(new[]
        {
            0.25f, -0.5f, 0.75f, -1f,
            1.25f, -1.5f, 1.75f, -2f,
        }, new[] { 2, 4 });
        var residentInput = gpu.TensorAddScalar(input, 0f);
        var residentGamma = gpu.TensorAddScalar(gamma, 0f);
        var residentBeta = gpu.TensorAddScalar(beta, 0f);
        var residentGradOutput = gpu.TensorAddScalar(gradOutput, 0f);

        var batchInput = new Tensor<float>(new[]
        {
            -3f, -2f, -1f, 0f,
            1f, 2f, 3f, 4f,
            5f, 6f, 7f, 8f,
            9f, 10f, 11f, 12f,
        }, new[] { 2, 2, 2, 2 });
        var batchGamma = new Tensor<float>(new[] { 0.75f, 1.25f }, new[] { 2 });
        var batchBeta = new Tensor<float>(new[] { -0.5f, 0.5f }, new[] { 2 });
        var residentBatchInput = gpu.TensorAddScalar(batchInput, 0f);
        var residentBatchGamma = gpu.TensorAddScalar(batchGamma, 0f);
        var residentBatchBeta = gpu.TensorAddScalar(batchBeta, 0f);
        Tensor<float> runningMean = gpu.TensorAddScalar(
            new Tensor<float>(new[] { 0f, 0f }, new[] { 2 }), 0f);
        Tensor<float> runningVar = gpu.TensorAddScalar(
            new Tensor<float>(new[] { 1f, 1f }, new[] { 2 }), 0f);

        GpuLaunchProbe.Reset();
        var (layerOutput, saveMean, saveInvVar) = gpuEngine.LayerNormGpu(
            residentInput, residentGamma, residentBeta, 1e-5);
        var (gradInput, gradGamma, gradBeta) = gpuEngine.LayerNormBackwardGpu(
            residentGradOutput, residentInput, residentGamma, saveMean, saveInvVar, 1e-5);
        var (batchOutput, batchSaveMean, batchSaveVar) = gpuEngine.FusedBatchNormGpu(
            residentBatchInput, residentBatchGamma, residentBatchBeta,
            ref runningMean, ref runningVar, 1e-5, 0.1, training: true);

        Assert.Equal(0, GpuLaunchProbe.Readbacks);
        foreach (var tensor in new[]
        {
            layerOutput, saveMean, saveInvVar, gradInput, gradGamma, gradBeta,
            batchOutput, batchSaveMean!, batchSaveVar!, runningMean, runningVar,
        })
        {
            Assert.True(AiDotNet.Tensors.Helpers.HostSync.IsPending(
                tensor.DataVector));
        }

        var expectedLayerOutput = cpu.LayerNorm(
            input, gamma, beta, 1e-5, out var expectedMean, out var expectedVariance);
        var expectedGradInput = cpu.LayerNormBackward(
            gradOutput, input, gamma, expectedMean, expectedVariance, 1e-5,
            out var expectedGradGamma, out var expectedGradBeta);
        var filledGradOutput = new Tensor<float>(input.Shape.ToArray());
        gpu.TensorFill(filledGradOutput, 1f);
        GpuLaunchProbe.Reset();
        var publicGradInput = ((IEngine)gpu).LayerNormBackward(
            filledGradOutput, input, gamma, expectedMean, expectedVariance, 1e-5,
            out var publicGradGamma, out var publicGradBeta);
        var expectedPublicGradInput = cpu.LayerNormBackward(
            filledGradOutput, input, gamma, expectedMean, expectedVariance, 1e-5,
            out var expectedPublicGradGamma, out var expectedPublicGradBeta);
        Assert.Equal(0, GpuLaunchProbe.Readbacks);
        var expectedBatchOutput = cpu.BatchNorm(
            batchInput, batchGamma, batchBeta, 1e-5, out _, out _);

        AssertClose(expectedLayerOutput, layerOutput, 1e-4f);
        AssertClose(expectedGradInput, gradInput, 1e-4f);
        AssertClose(expectedGradGamma, gradGamma, 1e-4f);
        AssertClose(expectedGradBeta, gradBeta, 1e-4f);
        AssertClose(expectedPublicGradInput, publicGradInput, 1e-4f);
        AssertClose(expectedPublicGradGamma, publicGradGamma, 1e-4f);
        AssertClose(expectedPublicGradBeta, publicGradBeta, 1e-4f);
        AssertClose(expectedBatchOutput, batchOutput, 1e-4f);
    }

    #endregion

    #region Helper Methods

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float tolerance)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var expectedData = expected.GetDataArray();
        var actualData = actual.GetDataArray();
        for (int i = 0; i < expectedData.Length; i++)
            Assert.True(AreCloseRelative(expectedData[i], actualData[i], tolerance),
                $"Tensor mismatch at {i}: CPU={expectedData[i]}, GPU={actualData[i]}");
    }

    /// <summary>
    /// Creates a signaling NaN value.
    /// Uses unsafe code to avoid BitConverter.Int32BitsToSingle which is not available in .NET Framework 4.7.1.
    /// </summary>
    private static unsafe float CreateSignalingNaN()
    {
        int bits = 0x7F800001; // Signaling NaN bit pattern
        return *(float*)&bits;
    }

    private static unsafe float Int32BitsToSingleCompat(int bits) => *(float*)&bits;

    #endregion
}
