using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Linalg.CholeskyInverse on a GPU engine inverts on the device (triangular inverse, then a GEMM); it must agree with the
/// host path on both triangles, batched, at sizes inside and past one 64-wide block.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class CholeskyInverseGpuTests
{
    [SkippableTheory]
    [InlineData(4, 1, false)]
    [InlineData(64, 1, false)]
    [InlineData(200, 1, false)]
    [InlineData(130, 3, true)]
    [InlineData(256, 2, false)]
    [InlineData(512, 1, true)]
    public void OnTheGpu_MatchesTheHostInverse(int n, int batch, bool upper) => Run(n, batch, upper, factorOnTheGpu: false);

    // The optimizer's chain: the factor itself comes from the GPU Cholesky, so the inverse reads a device-resident factor.
    [SkippableTheory]
    [InlineData(64, 1)]
    [InlineData(200, 1)]
    [InlineData(130, 3)]
    [InlineData(512, 1)]
    [InlineData(700, 2)]
    public void FactoredOnTheGpu_MatchesTheHostInverse(int n, int batch) => Run(n, batch, upper: false, factorOnTheGpu: true);

    private static void Run(int n, int batch, bool upper, bool factorOnTheGpu)
    {
        DirectGpuTensorEngine gpu;
        try { gpu = new DirectGpuTensorEngine(); }
        catch { Skip.If(true, "No GPU backend"); return; }
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }

        var random = new Random(n * 7 + batch);
        int rows = n + 8;
        var a = new float[batch * n * n];
        for (int b = 0; b < batch; b++)
        {
            var x = new double[rows * n];
            for (int i = 0; i < x.Length; i++) x[i] = random.NextDouble() * 2 - 1;
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    double s = i == j ? 0.1 * rows : 0;
                    for (int r = 0; r < rows; r++) s += x[r * n + i] * x[r * n + j];
                    a[b * n * n + i * n + j] = (float)s;
                }
        }
        var shape = batch == 1 ? new[] { n, n } : new[] { batch, n, n };
        var (hostFactor, _) = Linalg.CholeskyEx(new Tensor<float>(a, shape), upper);
        var host = Linalg.CholeskyInverse(hostFactor, upper).Contiguous().AsSpan().ToArray();
        var factor = hostFactor;

        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        float[] device;
        try
        {
            if (factorOnTheGpu)
            {
                var resident = gpu.TensorAdd(new Tensor<float>(a, shape), new Tensor<float>(new float[a.Length], shape));
                // Cholesky (no info read) on the device, compared with the host factor first.
                factor = Linalg.Cholesky(resident, upper);
                var onDevice = factor.Contiguous().AsSpan().ToArray();
                var expected = hostFactor.Contiguous().AsSpan().ToArray();
                double big = 0;
                foreach (var v in expected) big = Math.Max(big, Math.Abs(v));
                for (int i = 0; i < expected.Length; i++)
                    Assert.True(Math.Abs(expected[i] - onDevice[i]) <= 1e-4 * big, $"factor [{i}]: {expected[i]} vs {onDevice[i]}");
            }
            Assert.NotNull(gpu.TryGpuCholeskyInverse(factor, upper));
            device = Linalg.CholeskyInverse(factor, upper).Contiguous().AsSpan().ToArray();
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu.Dispose();
        }

        double scale = 0;
        foreach (var v in host) scale = Math.Max(scale, Math.Abs(v));
        for (int i = 0; i < host.Length; i++)
            Assert.True(Math.Abs(host[i] - device[i]) <= 2e-4 * scale, $"[{i}]: host {host[i]} vs device {device[i]} (max |host| {scale})");
    }

    // Past the former 256 cap the device factor still reports the first failing minor through CholeskyEx.
    [SkippableFact]
    public void NotPositiveDefinite_OnTheGpu_ReportsTheMinor()
    {
        DirectGpuTensorEngine gpu;
        try { gpu = new DirectGpuTensorEngine(); }
        catch { Skip.If(true, "No GPU backend"); return; }
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        const int n = 400;
        var a = new float[n * n];
        for (int i = 0; i < n; i++) a[i * n + i] = i == 300 ? -1f : 2f;
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            var (_, info) = Linalg.CholeskyEx(gpu.TensorAdd(new Tensor<float>(a, new[] { n, n }), new Tensor<float>(new float[n * n], new[] { n, n })));
            Assert.Equal(301, info.ToArray()[0]);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu.Dispose();
        }
    }
}
