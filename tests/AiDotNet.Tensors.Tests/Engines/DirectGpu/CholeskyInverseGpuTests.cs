using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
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
                // Cholesky (no info read) on the device, compared with the host factor first. The device path must take
                // it: a fallback to the host would pass the comparison without testing the device factor.
                Assert.NotNull(gpu.TryGpuCholesky(resident, upper, readInfo: false).Factor);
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
            var resident = gpu.TensorAdd(new Tensor<float>(a, new[] { n, n }), new Tensor<float>(new float[n * n], new[] { n, n }));
            // The device factorization itself reports the minor (a host fallback would too, and prove nothing).
            var (deviceFactor, deviceInfo) = gpu.TryGpuCholesky(resident, upper: false, readInfo: true);
            Assert.NotNull(deviceFactor);
            Assert.NotNull(deviceInfo);
            Assert.Equal(301, deviceInfo!.ToArray()[0]);
            var (_, info) = Linalg.CholeskyEx(resident);
            Assert.Equal(301, info.ToArray()[0]);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu.Dispose();
        }
    }

    private static DirectGpuTensorEngine? Gpu()
    {
        DirectGpuTensorEngine gpu;
        try { gpu = new DirectGpuTensorEngine(); }
        catch { return null; }
        if (gpu.IsGpuAvailable) return gpu;
        gpu.Dispose();
        return null;
    }

    private static Tensor<float> Resident(DirectGpuTensorEngine gpu, float[] a, int[] shape)
        => gpu.TensorAdd(new Tensor<float>(a, shape), new Tensor<float>(new float[a.Length], shape));

    // Past one leaf the factor is built blockwise; an upper factor must read A's upper triangle, as the host does.
    [SkippableFact]
    public void BlockedUpperFactor_ReadsTheUpperTriangle()
    {
        var gpu = Gpu();
        Skip.If(gpu is null, "No GPU available");
        const int n = 129;
        var a = new float[n * n];
        for (int i = 0; i < n; i++) a[i * n + i] = 1f;
        a[128] = 0.5f;           // A[0,128]; A[128,0] stays 0
        var host = Linalg.CholeskyEx(new Tensor<float>((float[])a.Clone(), new[] { n, n }), upper: true).Factor.ToArray();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu!;
        try
        {
            var device = Linalg.Cholesky(Resident(gpu!, a, new[] { n, n }), upper: true).Contiguous().AsSpan().ToArray();
            Assert.Equal(0.5f, device[128], 6);
            for (int i = 0; i < host.Length; i++) Assert.True(Math.Abs(host[i] - device[i]) <= 1e-5f, $"[{i}]: {host[i]} vs {device[i]}");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu!.Dispose();
        }
    }

    // The blocked device factor is one Linalg.Cholesky tape entry: a tape that walks its entries (a registered hook)
    // gets the same gradient as the host factor's, not a second one through the blocked GEMMs and concatenations.
    [SkippableFact]
    public void BlockedFactor_UnderATapeWithAHook_HasTheHostGradient()
    {
        var gpu = Gpu();
        Skip.If(gpu is null, "No GPU available");
        const int n = 129;
        var random = new Random(5);
        var a = new float[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++)
            {
                float v = i == j ? n : (float)(random.NextDouble() * 0.2 - 0.1);
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        var r = new float[n * n];
        for (int i = 0; i < r.Length; i++) r[i] = (float)(random.NextDouble() * 2 - 1);

        float[] Gradient(IEngine engine, Func<Tensor<float>> input)
        {
            var x = input();
            using var tape = new GradientTape<float>(new GradientTapeOptions { EnableHooks = true });
            tape.RegisterHook(x, g => g);
            var factor = Linalg.Cholesky(x);
            var loss = engine.ReduceSum(engine.TensorMultiply(factor, new Tensor<float>((float[])r.Clone(), new[] { n, n })), null);
            return tape.ComputeGradients(loss, new[] { x })[x].Contiguous().AsSpan().ToArray();
        }

        var cpu = new CpuEngine();
        var previous = AiDotNetEngine.Current;
        float[] expected, actual;
        try
        {
            AiDotNetEngine.Current = cpu;
            expected = Gradient(cpu, () => new Tensor<float>((float[])a.Clone(), new[] { n, n }));
            AiDotNetEngine.Current = gpu!;
            actual = Gradient(gpu!, () => Resident(gpu!, a, new[] { n, n }));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu!.Dispose();
        }
        double scale = 0;
        foreach (var v in expected) scale = Math.Max(scale, Math.Abs(v));
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-3 * scale, $"[{i}]: host {expected[i]} vs device {actual[i]}");
    }

    // d/dL sum(CholeskyInverse(L)) at L = diag(2, 3): the diagonal is -1/4 and -2/27 (torch's cholesky_inverse_backward).
    [SkippableFact]
    public void CholeskyInverse_OnTheGpu_RecordsItsGradient()
    {
        var gpu = Gpu();
        Skip.If(gpu is null, "No GPU available");
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu!;
        try
        {
            var l = Resident(gpu!, new[] { 2f, 0f, 0f, 3f }, new[] { 2, 2 });
            using var tape = new GradientTape<float>();
            var loss = gpu!.ReduceSum(Linalg.CholeskyInverse(l), null);
            var g = tape.ComputeGradients(loss, new[] { l })[l].ToArray();
            Assert.Equal(-0.25f, g[0], 5);
            Assert.Equal(-2f / 27f, g[3], 5);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu!.Dispose();
        }
    }
}
