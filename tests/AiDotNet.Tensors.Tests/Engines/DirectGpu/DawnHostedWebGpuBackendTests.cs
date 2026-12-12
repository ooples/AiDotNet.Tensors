#if NET7_0_OR_GREATER
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// One real <see cref="WebGpuBackend"/> for the test process, executing on Dawn through <see cref="DawnWebGpuHost"/>.
/// The backend and its device are process-wide singletons underneath, so this is one too. It is not thread-safe:
/// every test class that uses it belongs to the <c>DirectGpuSerial</c> collection.
/// </summary>
internal static class DawnHostedWebGpu
{
    private static readonly object Gate = new();
    private static bool s_tried;
    private static WebGpuBackend? s_backend;
    private static DawnWebGpuHost? s_host;
    private static string s_reason = "";
    // A startup that threw (as opposed to Dawn being absent): every test fails with it, not only the first.
    private static Exception? s_failure;

    public static DawnWebGpuHost? Host { get { lock (Gate) return s_host; } }

    /// <summary>The backend, or null when Dawn is not set up (AIDOTNET_WEBGPU_NODE_DIR) or has no adapter. A start-up
    /// that threw rethrows on every call, not only the first.</summary>
    public static WebGpuBackend? BackendOrNull()
    {
        lock (Gate)
        {
            StartOnceOrRethrow();
            return s_backend;
        }
    }

    /// <summary>The backend, or a skip when Dawn is not set up (AIDOTNET_WEBGPU_NODE_DIR) or has no adapter.</summary>
    public static WebGpuBackend BackendOrSkip()
    {
        lock (Gate)
        {
            StartOnceOrRethrow();
            if (s_backend is { } backend) return backend;
            Skip.If(true, s_reason);
            throw new InvalidOperationException(s_reason);   // unreachable: Skip.If(true) throws
        }
    }

    // The one start-up path of both accessors: it records a throwing Start and rethrows it on this and every later call.
    // Caller holds Gate.
    private static void StartOnceOrRethrow()
    {
        if (!s_tried)
        {
            s_tried = true;
            try { Start(); }
            catch (Exception ex) { s_failure = ex; }
        }
        if (s_failure is not null)
            throw new InvalidOperationException("The Dawn-hosted WebGPU backend failed to start.", s_failure);
    }

    private static void Start()
    {
        var host = DawnWebGpuHost.TryCreate();
        if (host is null)
        {
            s_reason = "Set AIDOTNET_WEBGPU_NODE_DIR to a directory with node_modules/webgpu (npm install webgpu).";
            return;
        }
        WebGpuNativeBindings.Host = host;
        var backend = new WebGpuBackend();
        bool initialized;
        try
        {
            initialized = backend.InitializeAsync().GetAwaiter().GetResult();
        }
        catch
        {
            // Release the node process and the binding before the failure propagates to BackendOrSkip.
            WebGpuNativeBindings.Host = null;
            host.Dispose();
            throw;
        }
        if (!initialized)
        {
            WebGpuNativeBindings.Host = null;
            host.Dispose();
            s_reason = "Dawn has no WebGPU adapter on this machine.";
            return;
        }
        s_host = host;
        s_backend = backend;
        AppDomain.CurrentDomain.ProcessExit += (_, _) => host.Dispose();
    }
}

/// <summary>
/// #1117 groundwork: the real WebGPU backend running on Dawn. These are the first tests that execute
/// <see cref="WebGpuBackend"/>'s own code and the shipped <c>webgpu-tensors.js</c> at all; until now every WebGPU
/// test either skipped ("WebGPU is not available") or ran a kernel's WGSL through a separate launcher.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class DawnHostedWebGpuBackendTests
{
    [SkippableTheory]
    [InlineData(1, 49152)]   // one vocabulary row: the work-group-per-row kernel
    [InlineData(5, 4097)]
    [InlineData(3, 512)]     // the row-kernel threshold
    [InlineData(4, 511)]     // just below it: one invocation per row
    public void ArgMaxArgMin_WideRows_MatchCpuScanExactly(int rows, int width)
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        using var direct = new DirectGpuEngine(backend, borrowsBackend: true);
        using var gpu = new DirectGpuTensorEngine(direct);
        var cpu = new CpuEngine();
        var values = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(
            GpuCpuConsistencyTests.WideRowArgExtremeCases(rows, width), new[] { rows, width });
        long launches = ((IArgExtremeRowLaunchCounter)backend).ArgExtremeRowLaunches;
        bool savedThrowOnFallback = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            Assert.Equal(cpu.TensorArgMax(values, 1).GetDataArray(), ((IEngine)gpu).TensorArgMax(values, 1).GetDataArray());
            Assert.Equal(cpu.TensorArgMin(values, 1).GetDataArray(), ((IEngine)gpu).TensorArgMin(values, 1).GetDataArray());
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedThrowOnFallback;
        }
        Assert.Equal(width >= ArgExtremeRows.MinWidth ? 2 : 0,
            ((IArgExtremeRowLaunchCounter)backend).ArgExtremeRowLaunches - launches);
    }

    [SkippableFact]
    public void Acosh_IsNaNBelowOne_AsOnTheCpu()
    {
        // WGSL acosh is undefined below 1; the kernel says NaN there explicitly, as the CPU engine does.
        var backend = DawnHostedWebGpu.BackendOrSkip();
        using var direct = new DirectGpuEngine(backend, borrowsBackend: true);
        using var gpu = new DirectGpuTensorEngine(direct);
        var values = new[] { -2f, 0f, 0.5f, 0.999f, 1f, 1.0001f, 2f, 1e10f, float.PositiveInfinity, float.NaN };
        var cpu = new CpuEngine().TensorAcosh(new AiDotNet.Tensors.LinearAlgebra.Tensor<float>((float[])values.Clone(), new[] { values.Length })).ToArray();
        var device = gpu.TensorAcosh(new AiDotNet.Tensors.LinearAlgebra.Tensor<float>((float[])values.Clone(), new[] { values.Length })).ToArray();
        for (int i = 0; i < values.Length; i++)
        {
            if (float.IsNaN(cpu[i])) Assert.True(float.IsNaN(device[i]), $"acosh({values[i]}): gpu {device[i]}, cpu NaN");
            else if (float.IsInfinity(cpu[i])) Assert.Equal(cpu[i], device[i]);
            else Assert.True(Math.Abs(cpu[i] - device[i]) <= 1e-5 * Math.Max(1.0, Math.Abs(cpu[i])), $"acosh({values[i]}): gpu {device[i]}, cpu {cpu[i]}");
        }
    }

    [SkippableTheory]
    [InlineData(3, 5)]
    [InlineData(5, 3)]
    [InlineData(1, 6)]
    public void CausalFlashAttention_WithUnequalLengths_MatchesCpu(int seqQ, int seqK)
    {
        // FlashAttention's causal mask is top-left (key j <= query i) on the CPU and the CUDA/OpenCL kernels. WebGPU ran
        // its forward through the SDPA kernel's KV-cache alignment (bottom-right) and its backward top-left.
        var backend = DawnHostedWebGpu.BackendOrSkip();
        using var direct = new DirectGpuEngine(backend, borrowsBackend: true);
        using var gpu = new DirectGpuTensorEngine(direct);
        var cpu = new CpuEngine();
        var rng = new Random(81);
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> Rand(int s)
        {
            var data = new float[2 * s * 4];
            for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 2 - 1);
            return new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(data, new[] { 1, 2, s, 4 });
        }
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> Copy(AiDotNet.Tensors.LinearAlgebra.Tensor<float> t)
            => new(t.ToArray(), (int[])t._shape.Clone());
        var q = Rand(seqQ); var k = Rand(seqK); var v = Rand(seqK); var g = Rand(seqQ);
        double scale = 0.5;
        var cy = cpu.FlashAttention(q, k, v, scale, true, out var cStats);
        cpu.FlashAttentionBackward(g, q, k, v, cy, cStats, scale, true, out var cdq, out var cdk, out var cdv);
        var gy = gpu.FlashAttention(Copy(q), Copy(k), Copy(v), scale, true, out var gStats);
        gpu.FlashAttentionBackward(Copy(g), Copy(q), Copy(k), Copy(v), gy, gStats, scale, true, out var gdq, out var gdk, out var gdv);
        void Close(string what, AiDotNet.Tensors.LinearAlgebra.Tensor<float> expected, AiDotNet.Tensors.LinearAlgebra.Tensor<float> actual)
        {
            float[] e = expected.ToArray(), a = actual.ToArray();
            for (int i = 0; i < e.Length; i++)
                Assert.True(Math.Abs(e[i] - a[i]) <= 1e-4, $"{what} seqQ={seqQ} seqK={seqK} [{i}]: gpu {a[i]}, cpu {e[i]}");
        }
        Close("output", cy, gy); Close("stats", cStats, gStats);
        Close("dQ", cdq, gdq); Close("dK", cdk, gdk); Close("dV", cdv, gdv);
    }

    [SkippableTheory]
    [InlineData("GeGLU")]
    [InlineData("SwiGLU")]
    [InlineData("ReGLU")]
    public void GatedLinearUnits_ActOnTheGate_AsOnTheCpu(string op)
    {
        // value * f(gate), the activation on the second half; the WGSL kernels applied f to the first half.
        var backend = DawnHostedWebGpu.BackendOrSkip();
        using var direct = new DirectGpuEngine(backend, borrowsBackend: true);
        using var gpu = new DirectGpuTensorEngine(direct);
        var rng = new Random(61);
        var data = new float[2 * 3 * 8];
        for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 4 - 2);
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> Run(IEngine e)
        {
            var x = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>((float[])data.Clone(), new[] { 2, 3, 8 });
            return op switch { "GeGLU" => e.GeGLU(x, -1), "SwiGLU" => e.SwiGLU(x, -1), _ => e.ReGLU(x, -1) };
        }
        float[] expected = Run(new CpuEngine()).ToArray(), actual = Run(gpu).ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5 * Math.Max(1.0, Math.Abs(expected[i])),
                $"{op}[{i}]: gpu {actual[i]}, cpu {expected[i]}");
    }

    [SkippableFact]
    public void EyeAndDotProduct_MatchTheCpu()
    {
        // Pins the WebGPU equivalents of the Vulkan eye (push constant) and dot-product (no reduction) defects.
        var backend = DawnHostedWebGpu.BackendOrSkip();
        using var direct = new DirectGpuEngine(backend, borrowsBackend: true);
        using var gpu = new DirectGpuTensorEngine(direct);
        Assert.Equal(new CpuEngine().TensorEye<float>(5).ToArray(), ((IEngine)gpu).TensorEye<float>(5).ToArray());
        var rng = new Random(91);
        var x = new float[70001];
        double expected = 0;
        for (int i = 0; i < x.Length; i++) { x[i] = (float)(rng.NextDouble() * 2 - 1); expected += (double)x[i] * x[i]; }
        float got = ((IEngine)gpu).TensorSumOfSquares(new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(x, new[] { x.Length }));
        Assert.True(Math.Abs(got - expected) <= 1e-4 * expected, $"sum of squares: gpu {got}, cpu {expected}");
    }

    [SkippableFact]
    public void HuberAndContrastiveLosses_MatchTheReference()
    {
        // WebGPU's Huber was SmoothL1 (the loss and gradient divided by delta), and its contrastive loss swapped the
        // labels and dropped the halves (CUDA and OpenCL: label 0 pulls the pair together, 1 pushes it past the margin).
        var backend = DawnHostedWebGpu.BackendOrSkip();
        var rng = new Random(17);
        float[] Inputs(int n) { var v = new float[n]; for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() * 4 - 2); return v; }

        const int n = 1000;
        const float delta = 0.75f;
        var p = Inputs(n);
        var t = Inputs(n);
        using var pb = backend.AllocateBuffer(p);
        using var tb = backend.AllocateBuffer(t);
        double huber = 0;
        for (int i = 0; i < n; i++)
        {
            double d = p[i] - t[i], a = Math.Abs(d);
            huber += a <= delta ? 0.5 * d * d : delta * (a - 0.5 * delta);
        }
        Assert.Equal(huber / n, backend.HuberLoss(pb, tb, n, delta), 3);
        using var hg = backend.AllocateBuffer(n);
        backend.HuberBackward(pb, tb, hg, n, delta);
        var hgr = backend.DownloadBuffer(hg);
        for (int i = 0; i < n; i++)
        {
            double d = p[i] - t[i];
            double expected = (Math.Abs(d) <= delta ? d : delta * Math.Sign(d)) / n;
            Assert.True(Math.Abs(expected - hgr[i]) <= 1e-6, $"huber grad[{i}]: expected {expected}, got {hgr[i]}");
        }

        const int batch = 3, dim = 7;
        const float margin = 2.5f;
        var a1 = Inputs(batch * dim);
        var b1 = Inputs(batch * dim);
        var labels = new float[] { 0f, 1f, 1f };
        using var ab = backend.AllocateBuffer(a1);
        using var bb = backend.AllocateBuffer(b1);
        using var lb = backend.AllocateBuffer(labels);
        double total = 0;
        var g1 = new double[batch * dim];
        for (int s = 0; s < batch; s++)
        {
            double distSq = 0;
            for (int d = 0; d < dim; d++) { double diff = a1[s * dim + d] - b1[s * dim + d]; distSq += diff * diff; }
            double dist = Math.Sqrt(distSq), md = Math.Max(0, margin - dist), y = labels[s];
            total += (1 - y) * 0.5 * distSq + y * 0.5 * md * md;
            double coeff = (1 - y) - (md > 0 && dist > 1e-7 ? y * (margin - dist) / dist : 0);
            for (int d = 0; d < dim; d++) g1[s * dim + d] = coeff * (a1[s * dim + d] - b1[s * dim + d]) / batch;
        }
        Assert.Equal(total / batch, backend.ContrastiveLoss(ab, bb, lb, batch, dim, margin), 4);
        using var grad1 = backend.AllocateBuffer(batch * dim);
        using var grad2 = backend.AllocateBuffer(batch * dim);
        backend.ContrastiveBackward(ab, bb, lb, grad1, grad2, batch, dim, margin);
        var r1 = backend.DownloadBuffer(grad1);
        var r2 = backend.DownloadBuffer(grad2);
        for (int i = 0; i < batch * dim; i++)
        {
            Assert.True(Math.Abs(g1[i] - r1[i]) <= 1e-5, $"contrastive grad1[{i}]: expected {g1[i]}, got {r1[i]}");
            Assert.True(Math.Abs(g1[i] + r2[i]) <= 1e-5, $"contrastive grad2[{i}]: expected {-g1[i]}, got {r2[i]}");
        }
    }

    [SkippableFact]
    public void BorrowedEngineDisposal_PreservesSharedBackend()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        using (var direct = new DirectGpuEngine(backend, borrowsBackend: true))
        using (var engine = new DirectGpuTensorEngine(direct))
        {
            var x = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new float[] { 1, 2 }, new[] { 2 });
            Assert.Equal(new float[] { 2, 3 }, engine.TensorAddScalar(x, 1f).ToArray());
        }
        Assert.True(backend.IsAvailable);
        using var buffer = backend.AllocateBuffer(new float[] { 3, 4 });
        Assert.Equal(new float[] { 3, 4 }, backend.DownloadBuffer(buffer));
    }

    [SkippableFact]
    public void XLstm_PackedGateBackwardMatchesCpuForAllSixInputs()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        using var direct = new DirectGpuEngine(backend, borrowsBackend: true);
        using var gpu = new DirectGpuTensorEngine(direct);
        var cpu = new CpuEngine();
        var inputs = Enumerable.Range(0, 6).Select(j =>
        {
            var shape = new[] { 2, 3, j < 3 ? 6 : 2 };
            return new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(
                Enumerable.Range(0, shape[0] * shape[1] * shape[2]).Select(i => j < 3 ? .2f * MathF.Sin(i + j) : .6f + .1f * MathF.Sin(i + j)).ToArray(), shape);
        }).ToArray();
        (float[] Output, float[][] Gradients) Evaluate(CpuEngine engine)
        {
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<float>();
            var output = engine.XLstmScanForward(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], 2);
            var gradients = tape.ComputeGradients(engine.ReduceSum(engine.TensorMultiply(output, output), null), inputs);
            return (output.ToArray(), inputs.Select(x => gradients[x].ToArray()).ToArray());
        }
        var expected = Evaluate(cpu); var actual = Evaluate(gpu);
        void Near(float[] left, float[] right)
        {
            Assert.Equal(left.Length, right.Length);
            for (int i = 0; i < left.Length; i++) Assert.InRange(Math.Abs(left[i] - right[i]), 0, 4e-4f * (1 + Math.Abs(left[i])));
        }
        Near(expected.Output, actual.Output);
        for (int i = 0; i < inputs.Length; i++) Near(expected.Gradients[i], actual.Gradients[i]);
    }
    [SkippableFact]
    public void Initializes_ThroughTheShippedModule_AndReportsTheDevice()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        Assert.True(backend.IsAvailable);
        Assert.False(string.IsNullOrWhiteSpace(WebGpuDevice.Instance.AdapterInfo));
        // The limits come from the module's getDeviceLimitsJson export. The binding used to import a name the
        // module does not export, so in a browser this call could not have resolved.
        var limits = backend.Limits;
        Assert.NotNull(limits);
        Assert.True(limits!.MaxComputeInvocationsPerWorkgroup >= 256, $"MaxComputeInvocationsPerWorkgroup = {limits.MaxComputeInvocationsPerWorkgroup}");
        Assert.True(limits.MaxStorageBufferBindingSize >= 128 * 1024 * 1024, $"MaxStorageBufferBindingSize = {limits.MaxStorageBufferBindingSize}");
        var calls = DawnHostedWebGpu.Host!.Calls;
        Assert.True(calls.ContainsKey("initializeWebGpu"));
        Assert.True(calls.ContainsKey("getDeviceLimitsJson"));
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(1000)]
    public void FloatBuffers_RoundTrip_Exactly_IncludingNonFiniteValues(int n)
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        var rng = new Random(3 + n);
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = (float)((rng.NextDouble() - 0.5) * 1e6);
        float[] special = { float.NaN, float.PositiveInfinity, float.NegativeInfinity, -0f, float.Epsilon, float.MaxValue, 1e-30f, 0.1f };
        for (int i = 0; i < Math.Min(n, special.Length); i++) data[n - 1 - i] = special[i];

        using var buffer = backend.AllocateBuffer(data);
        float[] back = backend.DownloadBuffer(buffer);
        Assert.Equal(n, back.Length);
        for (int i = 0; i < n; i++)
            Assert.True(BitConverter.SingleToInt32Bits(data[i]) == BitConverter.SingleToInt32Bits(back[i])
                    || (float.IsNaN(data[i]) && float.IsNaN(back[i])),
                $"[{i}] wrote {data[i]:R}, read {back[i]:R}");
    }

    [SkippableFact]
    public void ASmallRead_AfterALargeOne_ReturnsOnlyWhatWasAskedFor()
    {
        // The module pools its staging buffers and hands back any that is large enough, so the read after a large one
        // maps a buffer bigger than the request.
        var backend = DawnHostedWebGpu.BackendOrSkip();
        var large = new float[4096];
        for (int i = 0; i < large.Length; i++) large[i] = i;
        float[] small = { 10f, 20f, 30f };
        using var dLarge = backend.AllocateBuffer(large);
        using var dSmall = backend.AllocateBuffer(small);
        Assert.Equal(large, backend.DownloadBuffer(dLarge));
        Assert.Equal(small, backend.DownloadBuffer(dSmall));
        var destination = new float[3];
        backend.DownloadBuffer(dSmall, destination);
        Assert.Equal(small, destination);
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(6)]
    [InlineData(1001)]
    public void ByteBuffers_RoundTrip_AtLengthsThatAreNotWholeWords(int n)
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        var data = new byte[n];
        new Random(7 + n).NextBytes(data);
        data[0] = 0xFF;
        using var buffer = backend.AllocateByteBuffer(n);
        backend.UploadByteBuffer(buffer, data);
        Assert.Equal(data, backend.DownloadByteBuffer(buffer, n));
    }

    [SkippableFact]
    public void ElementwiseAndRowKernels_MatchTheCpu()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        const int rows = 7, cols = 33, n = rows * cols;
        var rng = new Random(11);
        float[] a = new float[n], b = new float[n];
        for (int i = 0; i < n; i++) { a[i] = (float)(rng.NextDouble() * 4 - 2); b[i] = (float)(rng.NextDouble() * 4 - 2); }
        using var da = backend.AllocateBuffer(a);
        using var db = backend.AllocateBuffer(b);
        using var dc = backend.AllocateBuffer(n);

        backend.Fill(dc, float.NaN, n);
        backend.Add(da, db, dc, n);
        float[] sum = backend.DownloadBuffer(dc);
        for (int i = 0; i < n; i++) Assert.Equal(a[i] + b[i], sum[i]);

        backend.Fill(dc, float.NaN, n);
        backend.Softmax(da, dc, rows, cols);
        float[] soft = backend.DownloadBuffer(dc);
        for (int r = 0; r < rows; r++)
        {
            double max = double.NegativeInfinity, total = 0;
            for (int c = 0; c < cols; c++) max = Math.Max(max, a[r * cols + c]);
            for (int c = 0; c < cols; c++) total += Math.Exp(a[r * cols + c] - max);
            for (int c = 0; c < cols; c++)
            {
                double expected = Math.Exp(a[r * cols + c] - max) / total;
                Assert.True(Math.Abs(expected - soft[r * cols + c]) <= 2e-6, $"softmax[{r},{c}]: expected {expected}, got {soft[r * cols + c]}");
            }
        }
    }
}
#endif
