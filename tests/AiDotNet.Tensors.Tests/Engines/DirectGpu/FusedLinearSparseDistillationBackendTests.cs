using System;
using System.Linq;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Diagnostics;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tensors.Tests.Engines.FusedLinearSparseDistillationTests;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// <see cref="IEngine.FusedLinearSparseTopKTailDistillationLoss{T}"/> on each GPU backend, from device-resident inputs,
/// against the float64 CPU reference of the unfused loss: the loss and every gradient, over several row chunks, with
/// nothing read back to the host between the forward and the gradients (a primitive without a device path on that
/// backend would show up as a download). Each backend's test skips where the backend is unavailable; the CI lanes that
/// run them select by name (Metal, Vulkan, OpenCl, Hip, Cuda).
/// </summary>
// Serial with every other DirectGpu suite: the Vulkan case borrows the process-wide VulkanBackend.Instance, and work
// on it from a parallel collection showed up in another suite's synchronization count.
[Collection("DirectGpuSerial")]
public sealed class FusedLinearSparseDistillationBackendTests
{
    private static bool RequireGpu =>
        string.Equals(Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS"), "1", StringComparison.Ordinal);

    // The OpenCL device the tests use (an index over every platform's GPUs, as OpenClBackend counts them).
    private static int OpenClDevice =>
        int.TryParse(Environment.GetEnvironmentVariable("AIDOTNET_TEST_OPENCL_DEVICE"), out int index) ? index : 0;

    // A backend that is absent or failed to initialize skips the test, except under AIDOTNET_REQUIRE_GPU_TESTS=1, where
    // the lane exists to run it and a skip would pass without one assertion.
    private static void Unavailable(string reason)
    {
        if (RequireGpu)
            throw new InvalidOperationException(reason + " (AIDOTNET_REQUIRE_GPU_TESTS=1 requires the backend).");
        Skip.If(true, reason);
    }

    private static void Check(IDirectGpuBackend backend, bool borrowed)
    {
        // The tensor engine does not own a DirectGpuEngine it is handed, so both are disposed here.
        using var direct = new DirectGpuEngine(backend, borrowsBackend: borrowed);
        using var engine = new DirectGpuTensorEngine(direct);
        if (!engine.IsGpuAvailable) { Unavailable("The backend did not initialize."); return; }
        // Labels (some ignored), T = 2, a bias, 10-row chunks with a ragged last one.
        var c = new Case(37, 8, 50, 5, true, true, 2.0, 0.5, 0, 31);
        var reference = Make(c, v => v);
        var x = Make(c, v => (float)v);
        foreach (bool readout in new[] { true, false })
        {
            var want = Reference(new CpuEngine(), reference, c, readout);
            var device = new Inputs<float>(
                engine.UploadToGpu(x.Hidden, GpuTensorRole.Input),
                engine.UploadToGpu(x.Weight, GpuTensorRole.Weight),
                x.Bias is null ? null : engine.UploadToGpu(x.Bias, GpuTensorRole.Weight),
                engine.UploadToGpu(x.Probs, GpuTensorRole.Input),
                x.Ids, x.Labels);
            Tensor<float> loss;
            System.Collections.Generic.Dictionary<Tensor<float>, Tensor<float>> grads;
            using (new ChunkScope(500L))
            using (var residency = GpuResidencyScope.Begin(captureOperations: true))
            {
                using (var tape = new GradientTape<float>())
                {
                    loss = engine.FusedLinearSparseTopKTailDistillationLoss(
                        device.Hidden, device.Weight, device.Bias, device.Probs, device.Ids, device.Labels,
                        c.Temperature, c.Alpha, computeReadoutGrads: readout);
                    grads = tape.ComputeGradients(loss, Sources(device, readout: true));
                }

                Assert.True(residency.Downloads == 0,
                    $"{backend.GetType().Name}: {residency.Downloads} downloads between the forward and the gradients: " +
                    string.Join("; ", residency.Events.Where(e => e.Kind == GpuTransferKind.DeviceToHost)
                        .Select(e => e.Operation ?? "?").Distinct()));
            }

            AssertClose(
                new Inputs<double>(reference.Hidden, reference.Weight, reference.Bias, reference.Probs, reference.Ids, reference.Labels),
                want, ToDouble(device, reference, (Convert.ToDouble(loss.ToArray()[0]), grads)), readout, rel: 1e-4);
        }
    }

    // The fused result keyed by the float64 inputs it corresponds to, so it compares against the float64 reference.
    private static (double Loss, System.Collections.Generic.Dictionary<Tensor<double>, Tensor<double>> Grads) ToDouble(
        Inputs<float> device, Inputs<double> reference,
        (double Loss, System.Collections.Generic.Dictionary<Tensor<float>, Tensor<float>> Grads) got)
    {
        var map = new System.Collections.Generic.List<(Tensor<float>, Tensor<double>)>
        {
            (device.Hidden, reference.Hidden), (device.Weight, reference.Weight), (device.Probs, reference.Probs),
        };
        if (device.Bias is not null && reference.Bias is not null) map.Add((device.Bias, reference.Bias));
        var grads = new System.Collections.Generic.Dictionary<Tensor<double>, Tensor<double>>();
        foreach (var (f, d) in map)
        {
            if (!got.Grads.TryGetValue(f, out var g)) continue;
            grads[d] = new Tensor<double>(g.ToArray().Select(v => (double)v).ToArray(), g.Shape.ToArray());
        }

        return (got.Loss, grads);
    }

    [SkippableFact]
    public void Cuda_FusedLinearSparseDistillation_matches_the_reference_on_the_device()
    {
        CudaBackend backend;
        try { backend = new CudaBackend(); }
        catch (Exception e) when (!RequireGpu) { Skip.If(true, "CUDA: " + e.Message); return; }
        if (!backend.IsAvailable) { backend.Dispose(); Unavailable("CUDA is not available."); return; }
        Check(backend, borrowed: false);
    }

    [SkippableFact]
    public void OpenCl_FusedLinearSparseDistillation_matches_the_reference_on_the_device()
    {
        OpenClBackend backend;
        try { backend = new OpenClBackend(OpenClDevice); }
        catch (Exception e) when (!RequireGpu) { Skip.If(true, "OpenCL: " + e.Message); return; }
        if (!backend.IsAvailable) { backend.Dispose(); Unavailable("OpenCL is not available."); return; }
        Check(backend, borrowed: false);
    }

    /// <summary>The recorded forward snapshots its ids on the device under the GPU op lease: with StrictGpuLeases on, a read
    /// of the backend without one throws.</summary>
    [SkippableFact]
    public void A_recorded_forward_snapshots_its_ids_under_the_gpu_op_lease()
    {
        OpenClBackend backend;
        try { backend = new OpenClBackend(OpenClDevice); }
        catch (Exception e) when (!RequireGpu) { Skip.If(true, "OpenCL: " + e.Message); return; }
        if (!backend.IsAvailable) { backend.Dispose(); Unavailable("OpenCL is not available."); return; }
        using var direct = new DirectGpuEngine(backend, borrowsBackend: false);
        using var engine = new DirectGpuTensorEngine(direct);
        if (!engine.IsGpuAvailable) { Unavailable("The backend did not initialize."); return; }
        var c = new Case(12, 6, 20, 3, true, false, 1.0, 0.0, 0, 41);
        var x = Make(c, v => (float)v);
        bool saved = GpuOpGate.Strict;
        GpuOpGate.Strict = true;
        try
        {
            using var tape = new GradientTape<float>();
            var loss = engine.FusedLinearSparseTopKTailDistillationLoss(
                engine.UploadToGpu(x.Hidden, GpuTensorRole.Input), engine.UploadToGpu(x.Weight, GpuTensorRole.Weight),
                x.Bias is null ? null : engine.UploadToGpu(x.Bias, GpuTensorRole.Weight),
                engine.UploadToGpu(x.Probs, GpuTensorRole.Input), x.Ids, x.Labels, c.Temperature, c.Alpha);
            Assert.True(AiDotNet.Tensors.Tests.TestHelpers.MathCompat.IsFinite(loss.ToArray()[0]));
        }
        finally
        {
            GpuOpGate.Strict = saved;
        }
    }

    [SkippableFact]
    public void Hip_FusedLinearSparseDistillation_matches_the_reference_on_the_device()
    {
        HipBackend backend;
        try { backend = new HipBackend(); }
        catch (Exception e) when (e is DllNotFoundException or PlatformNotSupportedException or TypeInitializationException
            or InvalidOperationException) { Unavailable("HIP: " + e.Message); return; }
        if (!backend.IsAvailable) { backend.Dispose(); Unavailable("HIP is not available."); return; }
        Check(backend, borrowed: false);
    }

    [SkippableFact]
    public void Metal_FusedLinearSparseDistillation_matches_the_reference_on_the_device()
    {
        Skip.IfNot(RuntimeInformation.IsOSPlatform(OSPlatform.OSX), "Metal is only available on macOS.");
        var backend = new MetalBackend();
        if (!backend.IsAvailable) { backend.Dispose(); Unavailable("Metal is not available."); return; }
        Check(backend, borrowed: false);
    }

#if NET7_0_OR_GREATER
    /// <summary>
    /// WebGPU's GEMM and sparse distillation WGSL kernels on Dawn (<see cref="DawnWebGpuKdBackend"/>), the rest of the
    /// composition on the OpenCL host that holds the buffers. Needs AIDOTNET_WEBGPU_NODE_DIR and an OpenCL device.
    /// </summary>
    [SkippableFact]
    public void WebGpuDawn_FusedLinearSparseDistillation_matches_the_reference_on_the_device()
    {
        using var dawn = DawnWgslLauncher.TryCreate();
        if (dawn is null) { Unavailable("Set AIDOTNET_WEBGPU_NODE_DIR to a directory with node_modules/webgpu (npm install webgpu)."); return; }
        using var host = new OpenClBackend(OpenClDevice);
        if (!host.IsAvailable) { Unavailable("OpenCL (the buffer host) is not available."); return; }
        Check(new DawnWebGpuKdBackend(host, dawn), borrowed: true);
        // The adapter hands every other op to OpenCL: the values alone cannot tell the WGSL kernels ran.
        int Ran(params string[] names) => names.Sum(n => dawn.Dispatched.TryGetValue(n, out int count) ? count : 0);
        Assert.True(Ran("MatMul", "MatMulTransposed") > 0, "the WGSL GEMM did not run");
        Assert.True(Ran("KdSparseFwdIndex", "KdSparseFwdDense") > 0, "the WGSL sparse forward did not run");
        Assert.True(Ran("KdSparseBwdIndex", "KdSparseBwdDense") > 0, "the WGSL student backward did not run");
        Assert.True(Ran("KdSparseBwdTeacher") > 0, "the WGSL teacher backward did not run");
    }

    /// <summary>
    /// A student tail with no mass (logits [0, -inf] past teacher id 0, which has probability .25) saves logSTail = -inf.
    /// The WGSL teacher kernel classifies it by its bits and gives the CPU's gradient (scale x -inf), rather than
    /// subtracting the infinity, which WGSL leaves indeterminate.
    /// </summary>
    [SkippableFact]
    public void WebGpuDawn_zero_student_tail_mass_gives_the_cpu_teacher_gradient()
    {
        using var dawn = DawnWgslLauncher.TryCreate();
        if (dawn is null) { Unavailable("Set AIDOTNET_WEBGPU_NODE_DIR to a directory with node_modules/webgpu (npm install webgpu)."); return; }
        using var host = new OpenClBackend(OpenClDevice);
        if (!host.IsAvailable) { Unavailable("OpenCL (the buffer host) is not available."); return; }

        float NegInf = float.NegativeInfinity;
        float[] TeacherGradient(IEngine engine, Func<Tensor<float>, Tensor<float>> place, float[] z, int[] id, float[] q)
        {
            var logits = place(new Tensor<float>(z, new[] { 1, z.Length }));
            var probs = place(new Tensor<float>(q, new[] { 1, q.Length }));
            var ids = new Tensor<int>(id, new[] { 1, id.Length });
            using var tape = new GradientTape<float>();
            var loss = engine.TensorSparseTopKTailDistillationLoss(logits, probs, ids, null, null, 1.0, 0.0);
            return tape.ComputeGradients(loss, new[] { probs })[probs].ToArray();
        }

        using var direct = new DirectGpuEngine(new DawnWebGpuKdBackend(host, dawn), borrowsBackend: true);
        using var engine = new DirectGpuTensorEngine(direct);
        if (!engine.IsGpuAvailable) { Unavailable("The backend did not initialize."); return; }
        var cases = new (float[] Z, int[] Id, float[] Q, string What)[]
        {
            (new[] { 0f, NegInf }, new[] { 0 }, new[] { 0.25f }, "tail -inf, selected finite: scale x -inf"),
            (new[] { 0f, NegInf, NegInf }, new[] { 0, 1 }, new[] { 0.25f, 0.25f },
                "tail -inf; slot 0 finite (-inf), slot 1 selected at -inf (+inf - +inf = NaN)"),
            (new[] { NegInf, 0f, 1f }, new[] { 0 }, new[] { 0.25f }, "selected -inf, finite tail: scale x +inf"),
        };
        foreach (var (z, id, q, what) in cases)
        {
            var want = TeacherGradient(new CpuEngine(), t => t, z, id, q);
            var got = TeacherGradient(engine, t => engine.UploadToGpu(t, GpuTensorRole.Input), z, id, q);
            Assert.True(dawn.Dispatched.ContainsKey("KdSparseBwdTeacher"), "the WGSL teacher backward did not run");
            Assert.True(want.Select(BitConverter.SingleToInt32Bits).SequenceEqual(got.Select(BitConverter.SingleToInt32Bits))
                    || want.Zip(got, (a, b) => float.IsNaN(a) && float.IsNaN(b) || a.Equals(b)).All(e => e),
                $"{what}: CPU [{string.Join(", ", want)}], WGSL [{string.Join(", ", got)}]");
        }
        Assert.True(float.IsNegativeInfinity(TeacherGradient(new CpuEngine(), t => t, cases[0].Z, cases[0].Id, cases[0].Q)[0]),
            "the CPU convention changed");
    }
#endif

    [SkippableFact]
    public void Vulkan_FusedLinearSparseDistillation_matches_the_reference_on_the_device()
    {
        var backend = VulkanBackend.Instance;
        if (!(backend.Initialize() && backend.IsGlslCompilerAvailable)) { Unavailable("Vulkan with a GLSL compiler is not available."); return; }
        Check(backend, borrowed: true);
    }
}
