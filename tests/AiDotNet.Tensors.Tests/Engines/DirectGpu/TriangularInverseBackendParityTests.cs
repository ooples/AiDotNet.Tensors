#if NET6_0_OR_GREATER
using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// <see cref="ITriangularInverseBackend.TryLinalgLowerTriangularInverse"/> (the <c>la_tril_inverse</c> kernel) on every
/// backend against a double-precision host inverse: batched, at a size inside one block and past it, with the strict
/// upper triangle of the output exactly zero.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class TriangularInverseBackendParityTests
{
    private static readonly (int Batch, int N)[] Shapes = { (1, 1), (3, 5), (2, 64), (1, 130) };

    // A well-conditioned lower-triangular factor: diagonal in [1, 2], off-diagonal entries scaled by 1/n.
    private static float[] Lower(int batch, int n, int seed)
    {
        var random = new Random(seed);
        var l = new float[batch * n * n];
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < n; i++)
                for (int j = 0; j <= i; j++)
                    l[(b * n + i) * n + j] = i == j
                        ? (float)(1.0 + random.NextDouble())
                        : (float)((random.NextDouble() * 2.0 - 1.0) / n);
        return l;
    }

    // Forward substitution in double, column by column: L·M = I.
    private static double[] HostInverse(float[] l, int batch, int n)
    {
        var m = new double[batch * n * n];
        for (int b = 0; b < batch; b++)
        {
            int o = b * n * n;
            for (int c = 0; c < n; c++)
                for (int i = c; i < n; i++)
                {
                    double sum = i == c ? 1.0 : 0.0;
                    for (int k = c; k < i; k++) sum -= l[o + i * n + k] * m[o + k * n + c];
                    m[o + i * n + c] = sum / l[o + i * n + i];
                }
        }
        return m;
    }

    private static void Check(IDirectGpuBackend backend)
    {
        var triangular = Assert.IsAssignableFrom<ITriangularInverseBackend>(backend);
        foreach (var (batch, n) in Shapes)
        {
            var l = Lower(batch, n, seed: batch * 100 + n);
            var expected = HostInverse(l, batch, n);
            using var lower = backend.AllocateBuffer(l);
            // Prefilled with a sentinel so a kernel that skips the upper triangle is caught.
            var sentinel = new float[batch * n * n];
            for (int i = 0; i < sentinel.Length; i++) sentinel[i] = 123.5f;
            using var inverse = backend.AllocateBuffer(sentinel);
            Assert.True(triangular.TryLinalgLowerTriangularInverse(lower, inverse, batch, n));
            var actual = backend.DownloadBuffer(inverse);
            for (int b = 0; b < batch; b++)
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                    {
                        int k = (b * n + i) * n + j;
                        if (j > i)
                            Assert.True(actual[k] == 0f, $"[{batch}x{n}] ({b},{i},{j}) above the diagonal: {actual[k]}");
                        else
                            Assert.True(Math.Abs(actual[k] - expected[k]) <= 1e-5 + 1e-5 * Math.Abs(expected[k]),
                                $"[{batch}x{n}] ({b},{i},{j}): expected {expected[k]:R}, got {actual[k]:R}");
                    }
        }
    }

    [SkippableFact]
    public void OpenCl_LowerTriangularInverse_MatchesHost()
    {
        using var backend = new OpenClBackend();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Vulkan_LowerTriangularInverse_MatchesHost()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Cuda_LowerTriangularInverse_MatchesHost()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Hip_LowerTriangularInverse_MatchesHost()
    {
        using var backend = new HipBackend();
        Skip.IfNot(backend.IsAvailable, "HIP is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Metal_LowerTriangularInverse_MatchesHost()
    {
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal is only available on macOS/iOS.");
        using var backend = new AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalBackend();
        Skip.IfNot(backend.IsAvailable, "Metal is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void WebGpuWgsl_LowerTriangularInverse_MatchesHost_OnDawn()
    {
        var dawn = DawnWgslLauncher.TryCreate();
        Skip.If(dawn is null, "Set AIDOTNET_WEBGPU_NODE_DIR to a directory with node_modules/webgpu (npm install webgpu).");
        using (dawn)
        {
            using var host = new OpenClBackend();
            Skip.IfNot(host.IsAvailable, "OpenCL (the buffer host) is not available.");
            Check(new DawnWebGpuBatchBackend(host, dawn!));
        }
    }
}
#endif
