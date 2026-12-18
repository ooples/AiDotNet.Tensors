using System.Linq;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Every OpenCL kernel name must come from exactly one compiled program. The kernel cache used to let a second program
/// replace the first's kernel of the same name, so a host call written for one signature launched another: mse_loss
/// (4 arguments set on a 5-argument kernel), hardtanh, contrastive_loss and others failed only on a real device.
/// </summary>
public class OpenClKernelNameUniquenessTests
{
    [SkippableFact]
    public void NoKernelNameIsRegisteredByTwoPrograms()
    {
        using var backend = new OpenClBackend();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        var duplicates = backend.ReregisteredKernelNames.OrderBy(n => n, System.StringComparer.Ordinal).ToList();
        Assert.True(duplicates.Count == 0,
            $"{duplicates.Count} kernel names were registered by more than one program: {string.Join(", ", duplicates)}");
    }

    [SkippableFact]
    public void LazyGeneralLossAndIndexProgram_KeepsLegacyMseLossBackward()
    {
        using var backend = new OpenClBackend();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        Skip.IfNot(backend.GeneralLossAndIndexReady, "OpenCL general loss/index program is not available on this device.");

        var duplicates = backend.ReregisteredKernelNames.OrderBy(n => n, System.StringComparer.Ordinal).ToList();
        Assert.True(duplicates.Count == 0,
            $"the lazy general loss/index program re-registered: {string.Join(", ", duplicates)}");

        // The legacy six-argument mse_loss_backward still binds and runs after the lazy program loaded.
        const int n = 5;
        var p = new float[] { 1f, -2f, 3f, 0.5f, 4f };
        var y = new float[] { 0f, -1f, 5f, 0.5f, 1f };
        using var gradOut = backend.AllocateBuffer(new[] { 3f });
        using var pb = backend.AllocateBuffer(p);
        using var yb = backend.AllocateBuffer(y);
        using var gb = backend.AllocateBuffer(n);
        backend.MseLossBackward(gradOut, pb, yb, gb, n, 1f / n);
        var g = backend.DownloadBuffer(gb);
        for (int i = 0; i < n; i++)
            Assert.Equal(3f * 2f * (p[i] - y[i]) / n, g[i], 5);
    }
}
