using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Ref = AiDotNet.Tensors.Tests.Engines.MixtureOfExpertsTests;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The fused MoE kernels (<see cref="IMoeKernelBackend"/>, <see cref="PortableMoe"/>) on every backend against the host
/// reference (<see cref="CpuEngine"/> in double): routing (ids, gates), the counting sort (perm, pos, ends), the per-sequence
/// loads, the forward output, and every gradient. Shapes put expert boundaries inside 64-row tiles, leave experts empty
/// (a bias of -100 keeps some unchosen), and use D and F that are not multiples of the 16-deep / 64-wide tiles. Every
/// output buffer starts as NaN, so an element a kernel fails to write fails the comparison.
/// </summary>
[Collection("DirectGpuSerial")]
public class MoeFusedPortTests
{
    // n, d, g, k, f, sequences, emptyExperts
    public static readonly TheoryData<int, int, int, int, int, int, int> Shapes = new()
    {
        { 5, 3, 4, 1, 2, 1, 0 },
        { 37, 20, 7, 3, 13, 1, 2 },
        { 200, 70, 16, 4, 33, 4, 3 },
        { 130, 64, 64, 8, 64, 2, 10 },
    };

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Cuda_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA backend did not initialize.");
        // The fp32 kernels: TF32 is disabled so the 1e-4 checks stay an exact-fp32 comparison (the tensor-core variants,
        // on by default on Ampere+, have their own test below).
        using (Fp32Gemms()) Check(backend, n, d, g, k, f, b, empty);
    }

    /// <summary>Disables TF32 (CudaDispatchPolicy.AllowTF32) until disposed, so the MoE GEMMs run fp32 FMA.</summary>
    internal static IDisposable Fp32Gemms()
    {
        bool before = CudaDispatchPolicy.AllowTF32;
        CudaDispatchPolicy.AllowTF32 = false;
        return new RestoreTf32(before);
    }

    private sealed class RestoreTf32 : IDisposable
    {
        private readonly bool _before;
        public RestoreTf32(bool before) => _before = before;
        public void Dispose() => CudaDispatchPolicy.AllowTF32 = _before;
    }

    /// <summary>
    /// The tensor-core GEMM variants (TF32 products, fp32 accumulate) on the same shapes: every grouped GEMM launches its
    /// tensor-core kernel, and the outputs and gradients match the reference within TF32 rounding (a 10-bit mantissa per
    /// product: about 1e-3 of the largest value). Routing, the sort and the loads stay exact.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Cuda_tensor_core_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA backend did not initialize.");
        bool before = CudaDispatchPolicy.AllowTF32;
        CudaDispatchPolicy.AllowTF32 = true;
        try
        {
            var moe = (IMoeKernelBackend)backend;
            Skip.IfNot(moe.MoeKernelsReady && moe.MoeTensorCoreGemm, "No tensor-core MoE GEMMs (compute capability below 8.0).");
            var recording = new RecordingMoeBackend(moe);
            Check(backend, n, d, g, k, f, b, empty, recording, gemmTolerance: 3e-3);
            foreach (var name in new[] { MoeKernelTemplate.Up, MoeKernelTemplate.Down, MoeKernelTemplate.DAct, MoeKernelTemplate.DX })
            {
                Assert.Contains(name + MoeKernelTemplate.TensorCoreSuffix, recording.Launched);
                Assert.DoesNotContain(name, recording.Launched);
            }
        }
        finally
        {
            CudaDispatchPolicy.AllowTF32 = before;
        }
    }

    /// <summary>
    /// With TF32 off, CUDA runs all six expert GEMMs on its autotuned grouped-GEMM kernels (CudaMoeGemmKernels), never
    /// the portable ones, and every tile shape matches the reference at fp32 tolerance.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Cuda_grouped_gemm_moe_runs_every_gemm_and_every_tile_matches_the_reference(int n, int d, int g, int k,
        int f, int b, int empty)
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA backend did not initialize.");
        var previous = CudaBackend.GroupedGemmForcedTile;
        using (Fp32Gemms())
        {
            try
            {
                var recording = new RecordingMoeBackend(backend);
                Check(backend, n, d, g, k, f, b, empty, recording);
                foreach (var gemm in new[] { MoeKernelTemplate.Up, MoeKernelTemplate.Down, MoeKernelTemplate.DAct,
                             MoeKernelTemplate.DX, MoeKernelTemplate.WUp, MoeKernelTemplate.WDown })
                {
                    Assert.Contains(gemm + CudaMoeGemmSuffix, recording.Launched);
                    Assert.DoesNotContain(gemm, recording.Launched);
                }
                int shapes = System.Math.Max(CudaMoeGemmKernels.RowTiles.Length, CudaMoeGemmKernels.WeightGradTiles.Length);
                for (int tile = 0; tile < shapes; tile++)
                {
                    CudaBackend.GroupedGemmForcedTile = tile;
                    Check(backend, n, d, g, k, f, b, empty);
                }
            }
            finally
            {
                CudaBackend.GroupedGemmForcedTile = previous;
            }
        }
    }

    // With TF32 disabled (AIDOTNET_DISABLE_TF32, or AllowTF32 = false) the expert GEMMs stay fp32 FMA.
    [SkippableFact]
    public void Cuda_moe_gemms_stay_fp32_when_tf32_is_disabled()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA backend did not initialize.");
        bool before = CudaDispatchPolicy.AllowTF32;
        CudaDispatchPolicy.AllowTF32 = false;
        try
        {
            Assert.False(((IMoeKernelBackend)backend).MoeTensorCoreGemm);
        }
        finally
        {
            CudaDispatchPolicy.AllowTF32 = before;
        }
    }

    /// <summary>The suffix <see cref="RecordingMoeBackend"/> records for a GEMM the backend ran with its own kernel.</summary>
    internal const string CudaMoeGemmSuffix = "_gg";

    internal sealed class RecordingMoeBackend : IMoeKernelBackend
    {
        private readonly IMoeKernelBackend _inner;
        public System.Collections.Generic.HashSet<string> Launched { get; } = new();
        public RecordingMoeBackend(IMoeKernelBackend inner) => _inner = inner;
        public bool MoeKernelsReady => _inner.MoeKernelsReady;
        public bool MoeTensorCoreGemm => _inner.MoeTensorCoreGemm;
        public bool MoeAsyncStagedGemm => _inner.MoeAsyncStagedGemm;
        public bool MoeBf16WeightGemm => _inner.MoeBf16WeightGemm;

        public void LaunchMoeKernel(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
        {
            Launched.Add(kernelName);
            _inner.LaunchMoeKernel(kernelName, groups, buffers, ints);
        }

        public bool TryLaunchMoeGemm(string gemm, in MoeShape s, IGpuBuffer[] buffers)
        {
            bool launched = _inner.TryLaunchMoeGemm(gemm, in s, buffers);
            if (launched) Launched.Add(gemm + CudaMoeGemmSuffix);
            return launched;
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void OpenCl_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        Skip.IfNot(DirectOpenClContext.IsAvailable && DirectOpenClContext.GetDeviceCount() > 0, "No OpenCL device.");
        using var backend = new OpenClBackend(deviceIndex: 0);
        Skip.IfNot(backend.IsAvailable, "OpenCL backend did not initialize.");
        Check(backend, n, d, g, k, f, b, empty);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Vulkan_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        Check(backend, n, d, g, k, f, b, empty);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Metal_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX),
            "Metal is only available on macOS.");
        using var backend = new MetalBackend();
        Skip.IfNot(backend.IsAvailable, "Metal is not available.");
        Check(backend, n, d, g, k, f, b, empty);
    }

#if NET7_0_OR_GREATER
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void WebGpu_fused_moe_matches_the_reference(int n, int d, int g, int k, int f, int b, int empty)
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        Check(backend, n, d, g, k, f, b, empty);
    }
#endif

    // HipBackend compiles the template's HIP dialect with hiprtc; it must also be valid CUDA C++ (NVRTC on this box).
    [SkippableFact]
    public void Hip_module_compiles_as_cuda_cxx()
    {
        Skip.IfNot(NvrtcNativeBindings.IsAvailable, "NVRTC is not available.");
        string source = MoeKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip);
        IntPtr program = IntPtr.Zero;
        Assert.Equal(NvrtcResult.Success, NvrtcNativeBindings.nvrtcCreateProgram(ref program, source, "moe_hip",
            0, IntPtr.Zero, IntPtr.Zero));
        try
        {
            var result = NvrtcNativeBindings.nvrtcCompileProgram(program, 1, new[] { "--gpu-architecture=compute_75" });
            Assert.True(result == NvrtcResult.Success, $"the HIP dialect did not compile ({result})");
        }
        finally
        {
            NvrtcNativeBindings.nvrtcDestroyProgram(ref program);
        }
    }

    // The portable kernels compile on every backend, so they keep to WebGPU's guaranteed 16 KB of workgroup storage.
    [Fact]
    public void Every_portable_kernel_fits_16_KB_of_shared_memory()
    {
        foreach (var spec in MoeKernelTemplate.Kernels)
            Assert.True(spec.SharedFloats * sizeof(float) <= 16384, $"{spec.Name} declares {spec.SharedFloats} floats");
    }

    // The tensor-core kernels compile only on CUDA (CudaBackend's tensor-core module) and declare static __shared__
    // arrays, whose per-block limit there is 48 KB; the cp.async-staged forward GEMMs hold three operand stages
    // (up 21.75 KB, down 41.75 KB).
    [Fact]
    public void Every_tensor_core_kernel_fits_CUDAs_48_KB_of_static_shared_memory()
    {
        foreach (var spec in MoeKernelTemplate.TensorCoreKernels)
            Assert.True(spec.SharedFloats * sizeof(float) <= 48 * 1024, $"{spec.Name} declares {spec.SharedFloats} floats");
    }

    [SkippableFact]
    public void Tensor_core_module_compiles_for_compute_capability_8_0()
    {
        Skip.IfNot(NvrtcNativeBindings.IsAvailable, "NVRTC is not available.");
        string source = MoeKernelTemplate.GetTensorCoreModuleSource();
        IntPtr program = IntPtr.Zero;
        Assert.Equal(NvrtcResult.Success, NvrtcNativeBindings.nvrtcCreateProgram(ref program, source, "moe_tc",
            0, IntPtr.Zero, IntPtr.Zero));
        try
        {
            // sm_80 rather than compute_80: NVRTC then assembles a cubin, so ptxas checks the kernels' resources (the
            // 48 KB static shared limit among them), not only that the source is valid.
            var result = NvrtcNativeBindings.nvrtcCompileProgram(program, 1, new[] { "--gpu-architecture=sm_80" });
            Assert.True(result == NvrtcResult.Success, $"the tensor-core module did not compile ({result})");
        }
        finally
        {
            NvrtcNativeBindings.nvrtcDestroyProgram(ref program);
        }
    }

    private sealed class MaxWorkgroupAssertingMoeBackend : IMoeKernelBackend
    {
        private readonly IMoeKernelBackend _inner;
        public int MaxObservedGroups { get; private set; }
        public MaxWorkgroupAssertingMoeBackend(IMoeKernelBackend inner) => _inner = inner;

        // The portable kernels' launch chunking is what this checks, so the CUDA grouped-GEMM kernels are not used.
        public bool TryLaunchMoeGemm(string gemm, in MoeShape s, IGpuBuffer[] buffers) => false;
        public bool MoeKernelsReady => _inner.MoeKernelsReady;
        public bool MoeTensorCoreGemm => _inner.MoeTensorCoreGemm;
        public bool MoeAsyncStagedGemm => _inner.MoeAsyncStagedGemm;
        public bool MoeBf16WeightGemm => _inner.MoeBf16WeightGemm;

        public void LaunchMoeKernel(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
        {
            Assert.True(groups > 0 && groups <= 65535, $"{kernelName} launched {groups} X workgroups (> 65535).");
            if (groups > MaxObservedGroups) MaxObservedGroups = groups;
            _inner.LaunchMoeKernel(kernelName, groups, buffers, ints);
        }
    }

    [SkippableFact]
    public void Vulkan_elementwise_moe_splits_launches_past_65535_workgroups()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        CheckLargeDispatchLimit(backend);
    }

    [SkippableFact]
    public void Cuda_elementwise_moe_splits_launches_past_65535_workgroups()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA backend did not initialize.");
        using (Fp32Gemms()) CheckLargeDispatchLimit(backend);
    }

    [SkippableFact]
    public void Vulkan_full_forward_sorts_16776961_slots_in_bounded_groups()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        CheckLargeSort(backend);
    }

    [SkippableFact]
    public void Cuda_full_forward_sorts_16776961_slots_in_bounded_groups()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA backend did not initialize.");
        // The 1e-5 checks are exact fp32: TF32 (on by default on Ampere+) rounds x and moves y[4096] by about 2e-5.
        using (Fp32Gemms()) CheckLargeSort(backend);
    }

    [SkippableFact]
    public void OpenCl_full_forward_sorts_16776961_slots_in_bounded_groups()
    {
        Skip.IfNot(DirectOpenClContext.IsAvailable && DirectOpenClContext.GetDeviceCount() > 0, "No OpenCL device.");
        using var backend = new OpenClBackend(deviceIndex: 0);
        Skip.IfNot(backend.IsAvailable, "OpenCL backend did not initialize.");
        CheckLargeSort(backend);
    }

    /// <summary>
    /// The largest admitted slot count with one expert (N = 16,776,961, D = G = K = F = B = 1): every slot lands on expert
    /// 0, so the sort is the identity, ends [NK] and the load NK. One sort group per expert used to scan all NK slots
    /// here (over a million barriers in a single group); each sort dispatch now covers one bounded slice.
    /// </summary>
    private static void CheckLargeSort(IDirectGpuBackend backend)
    {
        var moe = Assert.IsAssignableFrom<IMoeKernelBackend>(backend);
        Assert.True(moe.MoeKernelsReady, "the fused MoE kernels did not build");
        var capped = new MaxWorkgroupAssertingMoeBackend(moe);
        const int n = 16_776_961;
        var s = new MoeShape(n, 1, 1, 1, 1, 1);
        Assert.True(s.Admitted);

        var xHost = new float[n];
        for (int i = 0; i < n; i++) xHost[i] = (i % 1999) / 1999f - 0.5f;
        var scoresHost = new float[n];
        for (int i = 0; i < n; i++) scoresHost[i] = 0.5f;
        const float w1 = 0.75f, w3 = -1.25f, w2 = 0.5f;
        using var bx = backend.AllocateBuffer(xHost);
        using var bs = backend.AllocateBuffer(scoresHost);
        using var bw1 = backend.AllocateBuffer(new[] { w1 });
        using var bw3 = backend.AllocateBuffer(new[] { w3 });
        using var bw2 = backend.AllocateBuffer(new[] { w2 });
        IGpuBuffer Out(int count)
        {
            var buf = backend.AllocateBuffer(count);
            backend.Fill(buf, float.NaN, count);
            return buf;
        }
        using var ids = Out(n); using var gates = Out(n); using var ssum = Out(n); using var perm = Out(n);
        using var pos = Out(n); using var ends = Out(1); using var loads = Out(1);
        using var h13 = Out(2 * n); using var o = Out(n); using var y = Out(n);

        PortableMoe.Forward(capped, s, bx, bs, null, bw1, bw3, bw2, ids, gates, ssum, perm, pos, ends, loads, h13, o,
            y);
        backend.Synchronize();

        Assert.Equal((float)n, backend.DownloadBuffer(ends)[0]);
        Assert.Equal((float)n, backend.DownloadBuffer(loads)[0]);
        var permOut = backend.DownloadBuffer(perm);
        var posOut = backend.DownloadBuffer(pos);
        for (int i = 0; i < n; i++)
        {
            Assert.True(permOut[i] == i, $"perm[{i}] = {permOut[i]}, expected {i}");
            Assert.True(posOut[i] == i, $"pos[{i}] = {posOut[i]}, expected {i}");
        }
        var yOut = backend.DownloadBuffer(y);
        foreach (int t in new[] { 0, 4095, 4096, 8_388_607, 16_773_119, 16_773_120, n - 1 })
        {
            double h1 = xHost[t] * (double)w1, h3 = xHost[t] * (double)w3;
            double expected = h1 / (1 + Math.Exp(-h1)) * h3 * w2;
            Assert.True(Math.Abs(expected - yOut[t]) <= 1e-5 * Math.Max(1.0, Math.Abs(expected)),
                $"y[{t}]: expected {expected:R}, got {yOut[t]:R}");
        }
    }

    private static void CheckLargeDispatchLimit(IDirectGpuBackend backend)
    {
        var innerMoe = Assert.IsAssignableFrom<IMoeKernelBackend>(backend);
        Assert.True(innerMoe.MoeKernelsReady, "the fused MoE kernels did not build");
        var capped = new MaxWorkgroupAssertingMoeBackend(innerMoe);

        // 4,097 tokens x D = 4,096 = 16,781,312 elements -> 65,552 Combine workgroups (> 65,535).
        const int n = 4097, d = 4096, g = 2, k = 1, f = 1, b = 1;
        var s = new MoeShape(n, d, g, k, f, b);
        Assert.True(s.Admitted);

        var x = Ref.Random<float>(31, -0.5, 0.5, n, d);
        var sc = Ref.Random<float>(32, 0.1, 0.9, n, g);
        var w1 = Ref.Random<float>(33, -0.5, 0.5, g, d, f);
        var w3 = Ref.Random<float>(34, -0.5, 0.5, g, d, f);
        var w2 = Ref.Random<float>(35, -0.5, 0.5, g, f, d);
        var dy = Ref.Random<float>(36, -0.5, 0.5, n, d);

        var cpu = new CpuEngine();
        var ry = cpu.MoeSwiGluHost(x, sc, null, w1, w3, w2, k, b, out _, out var saved);
        var (rdx, rds, _, _, _) = cpu.MoeSwiGluGradients(dy, x, w1, w3, w2, saved);

        using var bx = backend.AllocateBuffer(x.ToArray());
        using var bs = backend.AllocateBuffer(sc.ToArray());
        using var bw1 = backend.AllocateBuffer(w1.ToArray());
        using var bw3 = backend.AllocateBuffer(w3.ToArray());
        using var bw2 = backend.AllocateBuffer(w2.ToArray());
        using var bdy = backend.AllocateBuffer(dy.ToArray());
        using var ids = backend.AllocateBuffer(n * k);
        using var gates = backend.AllocateBuffer(n * k);
        using var ssum = backend.AllocateBuffer(n);
        using var perm = backend.AllocateBuffer(n * k);
        using var pos = backend.AllocateBuffer(n * k);
        using var ends = backend.AllocateBuffer(g);
        using var loads = backend.AllocateBuffer(b * g);
        using var h13 = backend.AllocateBuffer(n * k * 2 * f);
        using var o = backend.AllocateBuffer(n * k * d);
        using var y = backend.AllocateBuffer(n * d);
        using var ds = backend.AllocateBuffer(n * g);
        using var dh13 = backend.AllocateBuffer(n * k * 2 * f);
        using var dxs = backend.AllocateBuffer(n * k * d);
        using var dx = backend.AllocateBuffer(n * d);
        using var dw1 = backend.AllocateBuffer(g * d * f);
        using var dw3 = backend.AllocateBuffer(g * d * f);
        using var dw2 = backend.AllocateBuffer(g * f * d);
        backend.Fill(y, float.NaN, n * d);
        backend.Fill(dx, float.NaN, n * d);

        PortableMoe.Forward(capped, s, bx, bs, null, bw1, bw3, bw2, ids, gates, ssum, perm, pos, ends, loads, h13, o, y);
        PortableMoe.Backward(capped, s, bdy, bx, bw1, bw3, bw2, ids, gates, ssum, perm, pos, ends, h13, o, ds, dh13, dxs, dx,
            dw1, dw3, dw2);
        backend.Synchronize();
        Assert.Equal(65535, capped.MaxObservedGroups);

        // Verify both chunk 0 and tail chunk (> 65535 * 256 = 16,776,960) match host reference.
        var yHost = Ref.D(ry);
        var yDev = backend.DownloadBuffer(y);
        var dxHost = Ref.D(rdx);
        var dxDev = backend.DownloadBuffer(dx);
        foreach (int idx in new[] { 0, 1023, 16_776_959, 16_776_960, 16_776_961, n * d - 1 })
        {
            Assert.True(Math.Abs(yHost[idx] - yDev[idx]) <= 1e-3 * Math.Max(1.0, Math.Abs(yHost[idx])),
                $"y[{idx}]: expected {yHost[idx]:R}, got {yDev[idx]:R}");
            Assert.True(Math.Abs(dxHost[idx] - dxDev[idx]) <= 1e-3 * Math.Max(1.0, Math.Abs(dxHost[idx])),
                $"dx[{idx}]: expected {dxHost[idx]:R}, got {dxDev[idx]:R}");
        }
        Close("dscores large", Ref.D(rds), backend.DownloadBuffer(ds), 1e-3);

        // Multi-slice Sort + full Forward/Backward parity when NK > MaxSortSlotsPerSlice (66,000 > 65,536) and B > 1.
        Check(backend, 33000, 2, 4, 2, 2, 3, 1);

        // Full Forward at N = 65535 * 256 + 1 = 16,776,961 (crosses 65,535 X-workgroups on Route & Combine and 257 Sort slices).
        const int nRoute = 65535 * 256 + 1;
        var largeShape = new MoeShape(nRoute, 1, 2, 1, 1, 1);
        Assert.True(largeShape.Admitted);
        var xLargeHost = new float[nRoute];
        var scoresHost = new float[nRoute * 2];
        for (int i = 0; i < nRoute; i++)
        {
            if ((i & 1) == 0)
            {
                xLargeHost[i] = 2.0f;
                scoresHost[i * 2] = 0.8f;
                scoresHost[i * 2 + 1] = 0.2f;
            }
            else
            {
                xLargeHost[i] = -1.0f;
                scoresHost[i * 2] = 0.2f;
                scoresHost[i * 2 + 1] = 0.8f;
            }
        }
        using var rX = backend.AllocateBuffer(xLargeHost);
        using var rScores = backend.AllocateBuffer(scoresHost);
        using var rW1 = backend.AllocateBuffer(new[] { 1.0f, 1.0f });
        using var rW3 = backend.AllocateBuffer(new[] { 2.0f, 3.0f });
        using var rW2 = backend.AllocateBuffer(new[] { 0.5f, 1.5f });
        using var rIds = backend.AllocateBuffer(nRoute);
        using var rGates = backend.AllocateBuffer(nRoute);
        using var rSsum = backend.AllocateBuffer(nRoute);
        using var rPerm = backend.AllocateBuffer(nRoute);
        using var rPos = backend.AllocateBuffer(nRoute);
        using var rEnds = backend.AllocateBuffer(2);
        using var rLoads = backend.AllocateBuffer(2);
        using var rH13 = backend.AllocateBuffer(nRoute * 2);
        using var rO = backend.AllocateBuffer(nRoute);
        using var rY = backend.AllocateBuffer(nRoute);
        backend.Fill(rY, float.NaN, nRoute);
        backend.Fill(rEnds, float.NaN, 2);
        backend.Fill(rLoads, float.NaN, 2);

        PortableMoe.Forward(capped, largeShape, rX, rScores, null, rW1, rW3, rW2,
            rIds, rGates, rSsum, rPerm, rPos, rEnds, rLoads, rH13, rO, rY);
        backend.Synchronize();

        const int expectedE0 = (nRoute + 1) / 2; // 8,388,481 even tokens
        const int expectedE1 = nRoute / 2;       // 8,388,480 odd tokens
        var endsOut = backend.DownloadBuffer(rEnds);
        var loadsOut = backend.DownloadBuffer(rLoads);
        Assert.Equal((float)expectedE0, endsOut[0]);
        Assert.Equal((float)nRoute, endsOut[1]);
        Assert.Equal((float)expectedE0, loadsOut[0]);
        Assert.Equal((float)expectedE1, loadsOut[1]);

        var permOut = backend.DownloadBuffer(rPerm);
        Assert.Equal(0.0f, permOut[0]);
        Assert.Equal((float)(nRoute - 1), permOut[expectedE0 - 1]);
        Assert.Equal(1.0f, permOut[expectedE0]);
        Assert.Equal((float)(nRoute - 2), permOut[nRoute - 1]);

        float expectedEvenY = (float)((2.0 / (1.0 + Math.Exp(-2.0))) * 4.0 * 0.5);
        float expectedOddY = (float)((-1.0 / (1.0 + Math.Exp(1.0))) * (-3.0) * 1.5);
        var yLargeOut = backend.DownloadBuffer(rY);
        Assert.InRange(Math.Abs(yLargeOut[0] - expectedEvenY), 0f, 1e-4f);
        Assert.InRange(Math.Abs(yLargeOut[1] - expectedOddY), 0f, 1e-4f);
        Assert.InRange(Math.Abs(yLargeOut[nRoute - 2] - expectedOddY), 0f, 1e-4f);
        Assert.InRange(Math.Abs(yLargeOut[nRoute - 1] - expectedEvenY), 0f, 1e-4f);

        // DScores across > 65,535 workgroups: dg[0] = o[0] * dy[t] = 3 * 5 = 15, dot = 15 * 0.6 = 9 -> ds[t, e] = (15 - 9) / 2 = 3.
        using var rDy = backend.AllocateBuffer(nRoute);
        using var rDs = backend.AllocateBuffer(nRoute * 2);
        backend.Fill(rO, 3.0f, nRoute);
        backend.Fill(rDy, 5.0f, nRoute);
        backend.Fill(rGates, 0.6f, nRoute);
        backend.Fill(rSsum, 2.0f, nRoute);
        backend.Fill(rDs, float.NaN, nRoute * 2);

        PortableMoe.LaunchDScores(capped, nRoute, 1, 2, 1, rO, rDy, rPos, rGates, rSsum, rIds, rDs);
        backend.Synchronize();
        var dsOut = backend.DownloadBuffer(rDs);
        Assert.Equal(3.0f, dsOut[(nRoute - 1) * 2]);
        Assert.Equal(0.0f, dsOut[(nRoute - 1) * 2 + 1]);
    }

    // ---- bf16 expert weights and non-finite weights ---------------------------------------------------------------

    /// <summary>
    /// The forward GEMMs over bf16 expert weights (<see cref="MoeKernelTemplate.Bf16WeightSuffix"/>, two values per 32-bit
    /// word) on every backend: bit-identical to the fp32 kernels over the same (bf16-rounded) weights, with no fp32 copy
    /// of the banks. Only CUDA had them; every other backend reported <see cref="IMoeKernelBackend.MoeBf16WeightGemm"/>
    /// false, so its MoE forward widened every bank to an fp32 temporary.
    /// </summary>
    [SkippableFact]
    public void OpenCl_bf16_weight_forward_matches_fp32_bit_for_bit()
    {
        Skip.IfNot(DirectOpenClContext.IsAvailable && DirectOpenClContext.GetDeviceCount() > 0, "No OpenCL device.");
        using var backend = new OpenClBackend(deviceIndex: 0);
        Skip.IfNot(backend.IsAvailable, "OpenCL backend did not initialize.");
        CheckBf16Weights(backend);
    }

    [SkippableFact]
    public void Vulkan_bf16_weight_forward_matches_fp32_bit_for_bit()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        CheckBf16Weights(backend);
    }

    [SkippableFact]
    public void Metal_bf16_weight_forward_matches_fp32_bit_for_bit()
    {
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX),
            "Metal is only available on macOS.");
        using var backend = new MetalBackend();
        Skip.IfNot(backend.IsAvailable, "Metal is not available.");
        CheckBf16Weights(backend);
    }

    [SkippableFact]
    public void Cuda_bf16_weight_forward_matches_fp32_bit_for_bit()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA backend did not initialize.");
        using (Fp32Gemms()) CheckBf16Weights(backend);
    }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_bf16_weight_forward_matches_fp32_bit_for_bit()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        CheckBf16Weights(backend);
    }
#endif

    /// <summary>
    /// A row tile shared by two experts, one of whose weights holds NaN and Inf: the other expert's tokens stay finite
    /// and match the reference, fp32 and bf16 weights alike. The tensor-core GEMMs (CUDA mma.sync, HIP MFMA) run each
    /// expert's pass over the whole tile with the other rows staged as zeros and kept one accumulator across the passes,
    /// so 0 * NaN reached every row of the tile; the FMA kernels skip the other rows.
    /// </summary>
    [SkippableFact]
    public void OpenCl_non_finite_expert_weights_stay_in_their_expert()
    {
        Skip.IfNot(DirectOpenClContext.IsAvailable && DirectOpenClContext.GetDeviceCount() > 0, "No OpenCL device.");
        using var backend = new OpenClBackend(deviceIndex: 0);
        Skip.IfNot(backend.IsAvailable, "OpenCL backend did not initialize.");
        CheckNonFiniteExpert(backend, 1e-4);
    }

    [SkippableFact]
    public void Vulkan_non_finite_expert_weights_stay_in_their_expert()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        CheckNonFiniteExpert(backend, 1e-4);
    }

    [SkippableFact]
    public void Metal_non_finite_expert_weights_stay_in_their_expert()
    {
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX),
            "Metal is only available on macOS.");
        using var backend = new MetalBackend();
        Skip.IfNot(backend.IsAvailable, "Metal is not available.");
        CheckNonFiniteExpert(backend, 1e-4);
    }

    [SkippableFact]
    public void Cuda_non_finite_expert_weights_stay_in_their_expert()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA backend did not initialize.");
        using (Fp32Gemms()) CheckNonFiniteExpert(backend, 1e-4);
        bool before = CudaDispatchPolicy.AllowTF32;
        CudaDispatchPolicy.AllowTF32 = true;
        try
        {
            var moe = (IMoeKernelBackend)backend;
            // Below compute capability 8.0 there are no tensor-core GEMMs to check. At 8.0 or above the module must have
            // built: a build failure would otherwise skip every tensor-core assertion below.
            if (backend.ComputeCapabilityMajorForTest < 8) return;
            Assert.True(moe.MoeTensorCoreGemm, "the tensor-core MoE module did not build on a compute capability 8.0+ device");
            bool staging = MoeKernelTemplate.AsyncStagingEnabled;
            string upAsync = MoeKernelTemplate.Up + MoeKernelTemplate.AsyncStagedSuffix + MoeKernelTemplate.SwiGluActSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            string downAsync = MoeKernelTemplate.Down + MoeKernelTemplate.AsyncStagedSuffix + MoeKernelTemplate.SwiGluActSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            string upRegister = MoeKernelTemplate.Up + MoeKernelTemplate.TensorCoreSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            string downRegister = MoeKernelTemplate.Down + MoeKernelTemplate.TensorCoreSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            try
            {
                // The register-staged and the cp.async-staged tensor-core bodies (the shape admits both). Each run
                // records its launches, so a dispatcher that ignored AsyncStagingEnabled could not pass by running
                // the same kernels twice.
                MoeKernelTemplate.AsyncStagingEnabled = false;
                var register = new RecordingMoeBackend(moe);
                CheckNonFiniteExpert(backend, 3e-3, register);
                Assert.Contains(upRegister, register.Launched);
                Assert.Contains(downRegister, register.Launched);
                Assert.DoesNotContain(upAsync, register.Launched);
                Assert.DoesNotContain(downAsync, register.Launched);

                MoeKernelTemplate.AsyncStagingEnabled = true;
                var async = new RecordingMoeBackend(moe);
                CheckNonFiniteExpert(backend, 3e-3, async);
                Assert.Contains(upAsync, async.Launched);
                Assert.Contains(downAsync, async.Launched);
            }
            finally
            {
                MoeKernelTemplate.AsyncStagingEnabled = staging;
            }
        }
        finally
        {
            CudaDispatchPolicy.AllowTF32 = before;
        }
    }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_non_finite_expert_weights_stay_in_their_expert()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        CheckNonFiniteExpert(backend, 1e-4);
    }
#endif

    /// <summary>
    /// The cp.async-staged forward GEMMs copy 16 bytes at a time from their operands' base addresses, so they run only
    /// when every one of those starts on a 16-byte boundary. A CUDA view (a contiguous input at a storage offset) starts
    /// at its parent's address plus the offset; it used to get the async kernel, whose every copy was then misaligned.
    /// </summary>
    [Fact]
    public void Async_staged_forward_gemms_need_16_byte_aligned_operands()
    {
        const int n = 8, d = 16, g = 2, k = 1, f = 64;
        var s = new MoeShape(n, d, g, k, f, 1);
        bool before = MoeKernelTemplate.AsyncStagingEnabled;
        MoeKernelTemplate.AsyncStagingEnabled = true;
        try
        {
            Assert.True(MoeKernelTemplate.AsyncStagingApplies(true, 2 * f, d, f) && MoeKernelTemplate.AsyncStagingApplies(false, d, f, f));
            string upAsync = MoeKernelTemplate.Up + MoeKernelTemplate.AsyncStagedSuffix + MoeKernelTemplate.SwiGluActSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            string downAsync = MoeKernelTemplate.Down + MoeKernelTemplate.AsyncStagedSuffix + MoeKernelTemplate.SwiGluActSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            string upRegister = MoeKernelTemplate.Up + MoeKernelTemplate.TensorCoreSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            string downRegister = MoeKernelTemplate.Down + MoeKernelTemplate.TensorCoreSuffix + MoeKernelTemplate.Bf16WeightSuffix;

            var aligned = ForwardKernels(s, xOffsetBytes: 0, w2OffsetBytes: 0);
            Assert.Contains(upAsync, aligned);
            Assert.Contains(downAsync, aligned);

            // x at 4, 8 and 12 bytes past a 16-byte boundary (a view at a storage offset of 1, 2 or 3 floats). The staged
            // pair passes the SwiGLU activation between its two kernels, so one misaligned operand sends both to the
            // register-staged pair (a staged down-projection would read an activation no register-staged up wrote).
            foreach (long offset in new[] { 4L, 8L, 12L })
            {
                var unalignedX = ForwardKernels(s, xOffsetBytes: offset, w2OffsetBytes: 0);
                Assert.Equal(new[] { upRegister, downRegister }, Gemms(unalignedX));
            }
            var unalignedW2 = ForwardKernels(s, xOffsetBytes: 0, w2OffsetBytes: 4);
            Assert.Equal(new[] { upRegister, downRegister }, Gemms(unalignedW2));
        }
        finally
        {
            MoeKernelTemplate.AsyncStagingEnabled = before;
        }
    }

    // The forward GEMM kernels among the launches, in order.
    private static string[] Gemms(System.Collections.Generic.List<string> launched) =>
        launched.FindAll(k => k.StartsWith(MoeKernelTemplate.Up, StringComparison.Ordinal) || k.StartsWith(MoeKernelTemplate.Down, StringComparison.Ordinal)).ToArray();

    // The kernels PortableMoe.Forward launches with bf16 weights on a tensor-core backend, x and w2 at the given byte
    // offsets from a 256-byte-aligned address.
    private static System.Collections.Generic.List<string> ForwardKernels(in MoeShape s, long xOffsetBytes, long w2OffsetBytes)
    {
        var be = new KernelNameRecordingMoeBackend();
        IGpuBuffer B(long address) => new AddressOnlyBuffer(new IntPtr(address));
        PortableMoe.Forward(be, s, B(0x10000 + xOffsetBytes), B(0x20000), null, B(0x30000), B(0x40000),
            B(0x50000 + w2OffsetBytes), B(0x60000), B(0x70000), B(0x80000), B(0x90000), B(0xA0000), B(0xB0000), B(0xC0000),
            B(0xD0000), B(0xE0000), B(0xF0000), bf16Weights: true);
        return be.Launched;
    }

    private sealed class KernelNameRecordingMoeBackend : IMoeKernelBackend
    {
        public System.Collections.Generic.List<string> Launched { get; } = new();
        public bool MoeKernelsReady => true;
        public bool MoeTensorCoreGemm => true;
        public bool MoeAsyncStagedGemm => true;
        public bool MoeBf16WeightGemm => true;
        public void LaunchMoeKernel(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints) => Launched.Add(kernelName);
        public bool TryLaunchMoeGemm(string gemm, in MoeShape s, IGpuBuffer[] buffers) => false;
    }

    // A device address and nothing else: PortableMoe reads only the handle of a buffer it does not launch on a device.
    private sealed class AddressOnlyBuffer : IGpuBuffer
    {
        public AddressOnlyBuffer(IntPtr handle) => Handle = handle;
        public IntPtr Handle { get; }
        public GpuElementType ElementType => GpuElementType.Float32;
        public int Size => 0;
        public long SizeInBytes => 0;
        public void Dispose() { }
    }

    private static uint Bits(float v) => BitConverter.ToUInt32(BitConverter.GetBytes(v), 0);

    private static float FromBits(uint u) => BitConverter.ToSingle(BitConverter.GetBytes(u), 0);

    // v rounded to bf16 (its upper 16 bits; NaN and Inf stay NaN and Inf).
    private static Tensor<float> Bf16Rounded(Tensor<float> t)
    {
        var r = new Tensor<float>(t._shape.ToArray());
        var src = t.GetDataArray();
        var dst = r.GetDataArray();
        for (int i = 0; i < src.Length; i++) dst[i] = FromBits(Bits(src[i]) & 0xFFFF0000u);
        return r;
    }

    // The bf16 values of t two per 32-bit word, the lower-addressed element in the low half (the weight-copy layout).
    private static float[] PackBf16(Tensor<float> t)
    {
        var v = t.GetDataArray();
        var words = new float[(v.Length + 1) / 2];
        for (int w = 0; w < words.Length; w++)
        {
            uint lo = Bits(v[2 * w]) >> 16;
            uint hi = 2 * w + 1 < v.Length ? Bits(v[2 * w + 1]) >> 16 : 0u;
            words[w] = FromBits(lo | (hi << 16));
        }
        return words;
    }

    private sealed class ForwardOutputs
    {
        public float[] H13 = Array.Empty<float>();
        public float[] O = Array.Empty<float>();
        public float[] Y = Array.Empty<float>();
    }

    private static ForwardOutputs RunForward(IDirectGpuBackend backend, in MoeShape s, Tensor<float> x, Tensor<float> sc,
        float[] w1, float[] w3, float[] w2, bool bf16Weights, IMoeKernelBackend? launcher = null)
    {
        var moe = launcher ?? Assert.IsAssignableFrom<IMoeKernelBackend>(backend);
        IGpuBuffer Out(int count)
        {
            var buf = backend.AllocateBuffer(count);
            backend.Fill(buf, float.NaN, count);
            return buf;
        }
        int nk = s.NK;
        using var bx = backend.AllocateBuffer(x.ToArray()); using var bs = backend.AllocateBuffer(sc.ToArray());
        using var bw1 = backend.AllocateBuffer(w1); using var bw3 = backend.AllocateBuffer(w3); using var bw2 = backend.AllocateBuffer(w2);
        using var ids = Out(nk); using var gates = Out(nk); using var ssum = Out(s.N); using var perm = Out(nk);
        using var pos = Out(nk); using var ends = Out(s.G); using var loads = Out(s.B * s.G);
        using var h13 = Out(nk * 2 * s.F); using var o = Out(nk * s.D); using var y = Out(s.N * s.D);
        PortableMoe.Forward(moe, s, bx, bs, null, bw1, bw3, bw2, ids, gates, ssum, perm, pos, ends, loads, h13, o, y,
            bf16Weights);
        backend.Synchronize();
        return new ForwardOutputs { H13 = backend.DownloadBuffer(h13), O = backend.DownloadBuffer(o), Y = backend.DownloadBuffer(y) };
    }

    private static void CheckBf16Weights(IDirectGpuBackend backend)
    {
        var moe = Assert.IsAssignableFrom<IMoeKernelBackend>(backend);
        Assert.True(moe.MoeKernelsReady, "the fused MoE kernels did not build");
        Assert.True(moe.MoeBf16WeightGemm, "the backend has no bf16-weight MoE GEMMs");
        // Expert boundaries inside 64-row tiles, partial column tiles, D and F off the 16 / 64 tiles, an odd bank size.
        foreach (var (n, d, g, k, f) in new[] { (70, 24, 6, 2, 20), (37, 13, 5, 3, 7) })
        {
            var s = new MoeShape(n, d, g, k, f, 1);
            var x = Ref.Random<float>(41, -1, 1, n, d);
            var sc = Ref.Random<float>(42, 0.05, 0.95, n, g);
            var w1 = Bf16Rounded(Ref.Random<float>(43, -0.5, 0.5, g, d, f));
            var w3 = Bf16Rounded(Ref.Random<float>(44, -0.5, 0.5, g, d, f));
            var w2 = Bf16Rounded(Ref.Random<float>(45, -0.5, 0.5, g, f, d));
            var fp32 = RunForward(backend, s, x, sc, w1.ToArray(), w3.ToArray(), w2.ToArray(), bf16Weights: false);
            var bf16 = RunForward(backend, s, x, sc, PackBf16(w1), PackBf16(w3), PackBf16(w2), bf16Weights: true);
            string label = $"N{n} D{d} G{g} K{k} F{f}";
            SameBits($"h13 {label}", fp32.H13, bf16.H13);
            SameBits($"o {label}", fp32.O, bf16.O);
            SameBits($"y {label}", fp32.Y, bf16.Y);
        }
    }

    private static void SameBits(string what, float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Bits(expected[i]) == Bits(actual[i]), $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    internal static void CheckNonFiniteExpert(IDirectGpuBackend backend, double tolerance, IMoeKernelBackend? launcher = null)
    {
        var moe = launcher ?? Assert.IsAssignableFrom<IMoeKernelBackend>(backend);
        Assert.True(moe.MoeKernelsReady, "the fused MoE kernels did not build");
        // 40 rows, one 64-row tile, both experts in it; even tokens pick expert 0, odd tokens expert 1. The shape admits
        // the async-staged CUDA kernels (D % 16, F % 64).
        const int n = 40, d = 16, g = 2, k = 1, f = 64;
        var s = new MoeShape(n, d, g, k, f, 1);
        var x = Ref.Random<float>(51, -1, 1, n, d);
        var sc = new Tensor<float>(new[] { n, g });
        for (int t = 0; t < n; t++)
        {
            sc[t, 0] = t % 2 == 0 ? 0.9f : 0.1f;
            sc[t, 1] = t % 2 == 0 ? 0.1f : 0.9f;
        }
        var w1 = Bf16Rounded(Ref.Random<float>(52, -0.5, 0.5, g, d, f));
        var w3 = Bf16Rounded(Ref.Random<float>(53, -0.5, 0.5, g, d, f));
        var w2 = Bf16Rounded(Ref.Random<float>(54, -0.5, 0.5, g, f, d));
        // The host reference for expert 0's tokens, which never read expert 1.
        var expected = Ref.D(new CpuEngine().MoeSwiGluHost(x, sc, null, w1, w3, w2, k, 1, out _, out _));
        w1[1, 3, 5] = float.NaN;
        w3[1, 0, 0] = float.PositiveInfinity;
        w2[1, 7, 2] = float.NegativeInfinity;

        foreach (bool bf16 in new[] { false, true })
        {
            if (bf16 && !moe.MoeBf16WeightGemm) continue;
            var outputs = bf16
                ? RunForward(backend, s, x, sc, PackBf16(w1), PackBf16(w3), PackBf16(w2), bf16Weights: true, launcher)
                : RunForward(backend, s, x, sc, w1.ToArray(), w3.ToArray(), w2.ToArray(), bf16Weights: false, launcher);
            double scale = Math.Max(1, expected.Max(Math.Abs));
            for (int t = 0; t < n; t += 2)
                for (int c = 0; c < d; c++)
                {
                    int i = t * d + c;
                    Assert.True(Math.Abs(expected[i] - outputs.Y[i]) <= tolerance * scale,
                        $"bf16 {bf16}: y[{t}, {c}] of an expert-0 token: expected {expected[i]:R}, got {outputs.Y[i]:R}");
                }
        }
    }

    internal static void Check(IDirectGpuBackend backend, int n, int d, int g, int k, int f, int b, int empty,
        IMoeKernelBackend? launcher = null, double gemmTolerance = 1e-4)
    {
        var moe = launcher ?? Assert.IsAssignableFrom<IMoeKernelBackend>(backend);
        Assert.True(moe.MoeKernelsReady, "the fused MoE kernels did not build");
        string label = $"N{n} D{d} G{g} K{k} F{f} B{b}";
        var s = new MoeShape(n, d, g, k, f, b);
        Assert.True(s.Admitted, label);
        int nk = n * k;

        var x = Ref.Random<float>(1, -1, 1, n, d);
        var sc = Ref.Random<float>(2, 0.05, 0.95, n, g);
        var bias = Ref.Random<float>(3, -0.3, 0.3, g);
        for (int e = 0; e < empty; e++) bias.GetDataArray()[(e * 7 + 1) % g] = -100f;   // never chosen
        var w1 = Ref.Random<float>(4, -0.5, 0.5, g, d, f);
        var w3 = Ref.Random<float>(5, -0.5, 0.5, g, d, f);
        var w2 = Ref.Random<float>(6, -0.5, 0.5, g, f, d);
        var dy = Ref.Random<float>(7, -1, 1, n, d);

        // The host reference, through the internal forward that also returns its routing.
        var cpu = new CpuEngine();
        var ry = cpu.MoeSwiGluHost(x, sc, bias, w1, w3, w2, k, b, out var rLoads, out var saved);
        var (rdx, rds, rdw1, rdw3, rdw2) = cpu.MoeSwiGluGradients(dy, x, w1, w3, w2, saved);

        IGpuBuffer Up(Tensor<float> t) => backend.AllocateBuffer(t.ToArray());
        IGpuBuffer Out(int count)
        {
            var buf = backend.AllocateBuffer(count);
            backend.Fill(buf, float.NaN, count);
            return buf;
        }
        using var bx = Up(x); using var bs = Up(sc); using var bb = Up(bias);
        using var bw1 = Up(w1); using var bw3 = Up(w3); using var bw2 = Up(w2); using var bdy = Up(dy);
        using var ids = Out(nk); using var gates = Out(nk); using var ssum = Out(n); using var perm = Out(nk);
        using var pos = Out(nk); using var ends = Out(g); using var loads = Out(b * g); using var h13 = Out(nk * 2 * f);
        using var o = Out(nk * d); using var y = Out(n * d);
        using var ds = Out(n * g); using var dh13 = Out(nk * 2 * f); using var dxs = Out(nk * d); using var dx = Out(n * d);
        using var dw1 = Out(g * d * f); using var dw3 = Out(g * d * f); using var dw2 = Out(g * f * d);

        PortableMoe.Forward(moe, s, bx, bs, bb, bw1, bw3, bw2, ids, gates, ssum, perm, pos, ends, loads, h13, o, y);
        PortableMoe.Backward(moe, s, bdy, bx, bw1, bw3, bw2, ids, gates, ssum, perm, pos, ends, h13, o, ds, dh13, dxs, dx,
            dw1, dw3, dw2);
        backend.Synchronize();

        Exact($"ids {label}", saved.Ids!.Select(v => (double)v).ToArray(), backend.DownloadBuffer(ids));
        Exact($"perm {label}", saved.Perm!.Select(v => (double)v).ToArray(), backend.DownloadBuffer(perm));
        Exact($"pos {label}", saved.Pos!.Select(v => (double)v).ToArray(), backend.DownloadBuffer(pos));
        var cumEnds = saved.Ends!.Select(v => (double)v).ToArray();
        Exact($"ends {label}", cumEnds, backend.DownloadBuffer(ends));
        Assert.True(empty == 0 || Enumerable.Range(0, g).Any(e => cumEnds[e] == (e == 0 ? 0 : cumEnds[e - 1])),
            $"{label}: no expert was left empty");
        Exact($"loads {label}", Ref.D(rLoads), backend.DownloadBuffer(loads));
        Close($"gates {label}", saved.Gates!, backend.DownloadBuffer(gates), 1e-5);
        Close($"y {label}", Ref.D(ry), backend.DownloadBuffer(y), gemmTolerance);
        Close($"dscores {label}", Ref.D(rds), backend.DownloadBuffer(ds), gemmTolerance);
        Close($"dx {label}", Ref.D(rdx), backend.DownloadBuffer(dx), gemmTolerance);
        Close($"dw1 {label}", Ref.D(rdw1), backend.DownloadBuffer(dw1), gemmTolerance);
        Close($"dw3 {label}", Ref.D(rdw3), backend.DownloadBuffer(dw3), gemmTolerance);
        Close($"dw2 {label}", Ref.D(rdw2), backend.DownloadBuffer(dw2), gemmTolerance);
    }

    private static void Exact(string what, double[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(expected[i] == actual[i], $"{what}[{i}]: expected {expected[i]}, got {actual[i]}");
    }

    private static void Close(string what, double[] expected, float[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Max(1, expected.Max(Math.Abs));
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * scale,
                $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }
}
