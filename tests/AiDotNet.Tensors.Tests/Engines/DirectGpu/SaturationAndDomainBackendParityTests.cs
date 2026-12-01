using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Backend kernels at the edges the generic differential harness reached only by accident: tanh of a saturated
/// argument (Vulkan's GLSL.std.450 Tanh returned Inf / Inf = NaN past |x| ~ 44), atanh outside its domain (GLSL and
/// WGSL leave it undefined, Metal clamped into the open interval), and hierarchical-softmax paths deeper than 32 levels
/// (a shift count of 32 or more is masked to five bits by GLSL, WGSL and MSL drivers, so level 0 of a 129-deep tree
/// read bit 0 of the class index).
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class SaturationAndDomainBackendParityTests
{
    private static void Verify(IDirectGpuBackend backend)
    {
        VerifyTanh(backend);
        VerifyAtanh(backend);
        VerifyHierarchicalSoftmaxPaths(backend, rows: 3, treeDepth: 129, numClasses: 2);
        VerifyHierarchicalSoftmaxPaths(backend, rows: 3, treeDepth: 65, numClasses: 3);
        VerifyHierarchicalSoftmaxPaths(backend, rows: 2, treeDepth: 3, numClasses: 5);
    }

    private static void VerifyTanh(IDirectGpuBackend backend)
    {
        float[] values = { -1e30f, -1000f, -129f, -50f, -10f, -9.5f, -0.5f, 0f, 0.5f, 9.5f, 10f, 50f, 129f, 1000f, 1e30f,
            float.NegativeInfinity, float.PositiveInfinity, float.NaN };
        float[] actual = Run(backend, values, static (b, input, output, size) => b.Tanh(input, output, size));
        for (int i = 0; i < values.Length; i++)
            AssertClose((float)Math.Tanh(values[i]), actual[i], $"tanh({values[i]})");
    }

    private static void VerifyAtanh(IDirectGpuBackend backend)
    {
        float[] values = { -1.75f, -1.0000001f, -1f, -0.999f, -0.5f, 0f, 0.25f, 0.5f, 0.999f, 1f, 1.0000001f, 1.25f, 1.75f,
            float.NegativeInfinity, float.PositiveInfinity, float.NaN };
        float[] actual = Run(backend, values, static (b, input, output, size) => b.Atanh(input, output, size));
        for (int i = 0; i < values.Length; i++)
            AssertClose(Atanh(values[i]), actual[i], $"atanh({values[i]})");
    }

    // IEEE atanh, which the CPU engine follows: NaN outside [-1, 1], +-Inf at +-1.
    private static float Atanh(float x)
    {
        if (float.IsNaN(x) || Math.Abs(x) > 1f) return float.NaN;
        if (x == 1f) return float.PositiveInfinity;
        if (x == -1f) return float.NegativeInfinity;
        return (float)(0.5 * Math.Log((1.0 + x) / (1.0 - x)));
    }

    private static void VerifyHierarchicalSoftmaxPaths(IDirectGpuBackend backend, int rows, int treeDepth, int numClasses)
    {
        var rng = new Random(treeDepth * 31 + numClasses);
        var acts = new float[rows * treeDepth];
        for (int i = 0; i < acts.Length; i++) acts[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

        using var actsBuffer = backend.AllocateBuffer(acts);
        using var output = backend.AllocateBuffer(rows * numClasses);
        backend.HierarchicalSoftmaxPaths(actsBuffer, output, rows, treeDepth, numClasses);
        float[] actual = backend.DownloadBuffer(output);

        for (int r = 0; r < rows; r++)
            for (int c = 0; c < numClasses; c++)
            {
                // CpuEngine.FusedHierarchicalSoftmax's path product: a bit past int's width is 0.
                double prob = 1.0;
                int node = 1;
                for (int level = 0; level < treeDepth; level++)
                {
                    int sh = treeDepth - level - 1;
                    bool goRight = sh < 32 && (c & (1 << sh)) != 0;
                    double g = 1.0 / (1.0 + Math.Exp(-acts[r * treeDepth + level]));
                    prob *= goRight ? g : 1.0 - g;
                    node = node * 2 + (goRight ? 1 : 0);
                    if (node >= numClasses) break;
                }
                AssertClose((float)prob, actual[r * numClasses + c],
                    $"hsoftmax path (treeDepth={treeDepth}, numClasses={numClasses}, row={r}, class={c})");
            }
    }

    private static float[] Run(IDirectGpuBackend backend, float[] values, Action<IDirectGpuBackend, IGpuBuffer, IGpuBuffer, int> op)
    {
        using var input = backend.AllocateBuffer(values);
        using var output = backend.AllocateBuffer(values.Length);
        op(backend, input, output, values.Length);
        return backend.DownloadBuffer(output);
    }

    // Transcendental kernels are not correctly rounded on every device; 1e-5 (absolute up to 1, relative above) is two
    // orders below what the bugs produced (NaN, a finite atanh outside the domain, a wrong path probability).
    private static void AssertClose(float expected, float actual, string what)
    {
        if (float.IsNaN(expected))
        {
            Assert.True(float.IsNaN(actual), $"{what}: expected NaN, got {actual}.");
            return;
        }
        if (float.IsInfinity(expected))
        {
            Assert.True(expected.Equals(actual), $"{what}: expected {expected}, got {actual}.");
            return;
        }
        Assert.False(float.IsNaN(actual) || float.IsInfinity(actual), $"{what}: expected {expected}, got {actual}.");
        double error = Math.Abs(actual - (double)expected) / Math.Max(1.0, Math.Abs(expected));
        Assert.True(error <= 1e-5, $"{what}: expected {expected}, got {actual} (scaled error {error:E3}).");
    }

    [SkippableFact]
    public void Cuda_saturates_tanh_honors_atanh_domain_and_deep_hsoftmax_paths()
    { using var backend = new CudaBackend(); Skip.IfNot(backend.IsAvailable, "CUDA unavailable."); Verify(backend); }

    [SkippableFact]
    public void Hip_saturates_tanh_honors_atanh_domain_and_deep_hsoftmax_paths()
    { using var backend = new HipBackend(); Skip.IfNot(backend.IsAvailable, "HIP unavailable."); Verify(backend); }

    [SkippableFact]
    public void OpenCl_saturates_tanh_honors_atanh_domain_and_deep_hsoftmax_paths()
    { using var backend = new OpenClBackend(); Skip.IfNot(backend.IsAvailable, "OpenCL unavailable."); Verify(backend); }

    [SkippableFact]
    public void Metal_saturates_tanh_honors_atanh_domain_and_deep_hsoftmax_paths()
    {
#if NET5_0_OR_GREATER
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal unavailable on this OS.");
#else
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX), "Metal unavailable on this OS.");
#endif
        using var backend = new MetalBackend(); Skip.IfNot(backend.IsAvailable, "Metal unavailable."); Verify(backend);
    }

    [SkippableFact]
    public void Vulkan_saturates_tanh_honors_atanh_domain_and_deep_hsoftmax_paths()
    { var backend = VulkanBackend.Instance; Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan unavailable."); Verify(backend); }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_saturates_tanh_honors_atanh_domain_and_deep_hsoftmax_paths()
    {
        var backend = DawnHostedWebGpu.BackendOrNull();
        Skip.If(backend is null || !backend.IsAvailable, "Dawn is not set up (AIDOTNET_WEBGPU_NODE_DIR).");
        if (backend is not null) Verify(backend);
    }
#endif
}
