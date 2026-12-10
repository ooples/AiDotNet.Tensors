#if NET5_0_OR_GREATER
using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Parity;

/// <summary>
/// Head-to-head networks against PyTorch (issue #1057): the same network, built from one spec with identical
/// weights and data, trained on both sides and compared.
/// </summary>
/// <remarks>
/// <para>
/// Every run checks that the two loss curves agree, because a timing is meaningless if the two sides are not
/// doing the same arithmetic. Each side is timed at its best: PyTorch over every execution mode it offers (eager,
/// channels_last, whole-step CUDA graph, every torch.compile mode, every CPU thread count) and Tensors over eager
/// and its compiled plan, each mode checked against the loss curve; the step ratio is best over best. Then:
/// </para>
/// <list type="bullet">
/// <item><b>Ratchet</b> (every PR): the ours/theirs step-time ratio may not rise above the ratio recorded for
/// this machine class in <c>parity/head-to-head-baseline.json</c>, beyond the measured noise.</item>
/// <item><b>Parity</b> (nightly, <c>Category=PyTorchParity</c>): fails whenever Tensors is slower than PyTorch
/// beyond the noise.</item>
/// </list>
/// <para>
/// Without Python and torch the case is skipped with the reason, never passed.
/// </para>
/// </remarks>
public abstract class HeadToHeadTestBase
{
    private const string BaselineFile = "parity/head-to-head-baseline.json";
    private readonly ITestOutputHelper _output;

    protected HeadToHeadTestBase(ITestOutputHelper output) => _output = output;

    private protected HeadToHeadNetworkHarness.CaseResult RunCase(string network, string device)
    {
        string root = PyTorchParityInventory.FindRepositoryRoot()
            ?? throw new InvalidOperationException("parity/ is missing from this checkout.");
        var (result, deferred) = HeadToHeadNetworkHarness.Run(root, network, device);
        Skip.If(deferred is not null, $"DEFERRED: {deferred?.Reason}");
        if (result is null) throw new InvalidOperationException("The harness returned neither a result nor a deferral.");

        Report(result);
        AssertLossesAgree(result);
        return result;
    }

    private void Report(HeadToHeadNetworkHarness.CaseResult r)
    {
        _output.WriteLine($"{r.Network} on {r.Device} [{r.MachineKey}]  torch {r.Torch.Version} vs {r.Tensors.Framework} {r.Tensors.Version}");
        // Which CPU tiles our side ran: a hosted runner of one CPU model may or may not expose AVX-512 (#1445), and the
        // 512-bit direct-convolution tiles can be switched off, so a ratio is only attributable with these.
        if (r.Device == "cpu")
            _output.WriteLine($"  cpu kernels: vector512={System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated} " +
                $"avx512f={System.Runtime.Intrinsics.X86.Avx512F.IsSupported} " +
                $"direct-conv-512={AiDotNet.Tensors.Engines.Simd.DirectConvAvx2.UsesAvx512Kernel} " +
                $"half-rate-512={AiDotNet.Tensors.Engines.Simd.CpuMicroarchitecture.HalfRateVector512}");
        _output.WriteLine($"  {"phase",-10} {"torch ms",10} {"ours ms",10} {"ratio",7}");
        foreach (var phase in new[] { "forward", "backward", "optimizer", "step" })
        {
            double theirs = r.Torch.Phases[phase].MedianMs, ours = r.Tensors.Phases[phase].MedianMs;
            _output.WriteLine($"  {phase,-10} {theirs,10:F3} {ours,10:F3} {ours / theirs,7:F2}");
        }

        _output.WriteLine("  (eager, synchronised at every phase boundary: reported, not gated)");
        foreach (var (side, sideResult) in new[] { ("torch", r.Torch), ("ours", r.Tensors) })
        {
            _output.WriteLine($"  {side} modes (whole step, min ms; best = {sideResult.BestMode}):");
            foreach (var m in sideResult.Modes)
                _output.WriteLine($"    {m.Name,-40} {m.Status,-8} {(m.Step is null ? "" : m.Step.MinMs.ToString("F3"))} {m.Reason}");
        }

        _output.WriteLine($"  best vs best: ours {r.Tensors.Best.MinMs:F3} ms ({r.Tensors.BestMode}), torch {r.Torch.Best.MinMs:F3} ms ({r.Torch.BestMode})");
        _output.WriteLine($"  step ratio (median of per-round min/min, gated) {r.StepRatio:F3}; per round " +
                          string.Join(", ", r.RoundStepRatios.Select(x => x.ToString("F3"))) +
                          $"; unpaired min/min {r.UnpairedMinRatio:F3}; median/median {r.MedianStepRatio:F3}; run noise {r.NoiseBand:P1}");
    }

    private static void AssertLossesAgree(HeadToHeadNetworkHarness.CaseResult r)
    {
        // The spec's own bounds: FP16 autocast cases agree to FP16 rounding, not FP32 (#1549).
        string root = PyTorchParityInventory.FindRepositoryRoot()
            ?? throw new InvalidOperationException("parity/ is missing from this checkout.");
        using var spec = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, "parity", "networks", r.Network + ".json")));
        var (first, later) = HeadToHeadNetworkHarness.LossTolerance(spec.RootElement);
        string? mismatch = HeadToHeadNetworkHarness.LossMismatch(r.Tensors.Losses, r.Torch.Losses, first, later);
        Assert.True(mismatch is null,
            $"{r.Network}: {mismatch} (ours against torch). The two sides are not training the same network, so " +
            "their timings are not comparable.");
    }

    private protected void AssertRatchet(HeadToHeadNetworkHarness.CaseResult r)
    {
        string root = PyTorchParityInventory.FindRepositoryRoot()
            ?? throw new InvalidOperationException("parity/ is missing from this checkout.");
        string key = $"{r.Network}:{r.Device}";
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(root, BaselineFile)));
        double band = doc.RootElement.GetProperty("noiseFloor").GetDouble();
        int baselineProtocol = doc.RootElement.TryGetProperty("protocol", out var protocolElement) ? protocolElement.GetInt32() : 1;
        Assert.True(baselineProtocol == HeadToHeadNetworkHarness.Protocol,
            $"{BaselineFile} was recorded under parity protocol {baselineProtocol}; the harness measures protocol " +
            $"{HeadToHeadNetworkHarness.Protocol}. Ratios under different protocols mean different things.");

        bool recorded = doc.RootElement.GetProperty("cases").TryGetProperty(key, out var perMachine)
                        && perMachine.TryGetProperty(r.MachineKey, out var baselineElement);
        Skip.IfNot(recorded,
            $"DEFERRED: no baseline for {key} on {r.MachineKey}. Measured ratio {r.StepRatio:F3}; add " +
            $"\"{r.MachineKey}\": {r.StepRatio:F3} under \"{key}\" in {BaselineFile} to start the ratchet.");

        double baseline = perMachine.GetProperty(r.MachineKey).GetDouble();
        Assert.True(r.StepRatio <= baseline * (1 + band),
            $"{key} regressed on {r.MachineKey}: Tensors takes {r.StepRatio:F3}x PyTorch's step time, above the " +
            $"recorded {baseline:F3}x plus {band:P0} noise.");
        if (r.StepRatio < baseline * (1 - band))
            _output.WriteLine($"  IMPROVED: {r.StepRatio:F3}x against a recorded {baseline:F3}x. Lower the baseline in " +
                              $"{BaselineFile} so the gain is locked in.");
    }

    private protected static void AssertParity(HeadToHeadNetworkHarness.CaseResult r, double target = 1.0)
    {
        const double band = 0.05;
        Assert.True(r.StepRatio <= target * (1 + band),
            $"{r.Network} on {r.Device}: Tensors takes {r.StepRatio:F3}x PyTorch's step time at its best (target {target:F2}x) " +
            $"(ours {r.Tensors.Best.MinMs:F3} ms {r.Tensors.BestMode}, torch {r.Torch.Best.MinMs:F3} ms {r.Torch.BestMode}). " +
            "Slowest eager phase: " + r.Tensors.Phases.Where(p => p.Key != "step")
                .OrderByDescending(p => p.Value.MinMs / r.Torch.Phases[p.Key].MinMs)
                .Select(p => $"{p.Key} {p.Value.MinMs / r.Torch.Phases[p.Key].MinMs:F2}x").First());
    }
}

/// <summary>CPU cases: the PR ratchet and the nightly parity check (see <see cref="HeadToHeadTestBase"/>).</summary>
[Collection("PyTorchHeadToHead")]
public sealed class HeadToHeadNetworkTests : HeadToHeadTestBase
{
    public HeadToHeadNetworkTests(ITestOutputHelper output) : base(output) { }

    [SkippableFact]
    public void Mlp_Cpu_DoesNotRegress() => AssertRatchet(RunCase("mlp", "cpu"));

    [SkippableFact]
    [Trait("Category", "PyTorchParity")]
    public void Mlp_Cpu_IsAsFastAsPyTorch() => AssertParity(RunCase("mlp", "cpu"));

    [SkippableFact]
    public void Cnn_Cpu_DoesNotRegress() => AssertRatchet(RunCase("cnn", "cpu"));

    [SkippableFact]
    [Trait("Category", "PyTorchParity")]
    public void Cnn_Cpu_IsAsFastAsPyTorch() => AssertParity(RunCase("cnn", "cpu"));

    [SkippableFact]
    public void Lstm_Cpu_DoesNotRegress() => AssertRatchet(RunCase("lstm", "cpu"));

    [SkippableFact]
    [Trait("Category", "PyTorchParity")]
    public void Lstm_Cpu_IsAsFastAsPyTorch() => AssertParity(RunCase("lstm", "cpu"));

    [SkippableFact]
    public void Gru_Cpu_DoesNotRegress() => AssertRatchet(RunCase("gru", "cpu"));

    // #1573: GRU training at most 0.6x PyTorch's step time on CPU.
    [SkippableFact]
    [Trait("Category", "PyTorchParity")]
    public void Gru_Cpu_IsAsFastAsPyTorch() => AssertParity(RunCase("gru", "cpu"), target: 0.6);

    [SkippableFact]
    public void Transformer_Cpu_DoesNotRegress() => AssertRatchet(RunCase("transformer", "cpu"));

    [SkippableFact]
    [Trait("Category", "PyTorchParity")]
    public void Transformer_Cpu_IsAsFastAsPyTorch() => AssertParity(RunCase("transformer", "cpu"));

    [SkippableFact]
    public void Resnet18_Cpu_DoesNotRegress() => AssertRatchet(RunCase("resnet18", "cpu"));

    [SkippableFact]
    [Trait("Category", "PyTorchParity")]
    public void Resnet18_Cpu_IsAsFastAsPyTorch() => AssertParity(RunCase("resnet18", "cpu"));
}

/// <summary>
/// CUDA cases, run by tools/parity/run-gpu.ps1 (<c>Category=PyTorchParityGpu</c>); hosted CI has no GPU. They share
/// the serial GPU collection so no other GPU test runs on the device while a step is being timed.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class HeadToHeadGpuNetworkTests : HeadToHeadTestBase
{
    public HeadToHeadGpuNetworkTests(ITestOutputHelper output) : base(output) { }

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpu")]
    public void Mlp_Cuda_DoesNotRegress() => AssertRatchet(RunCase("mlp", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpuTarget")]
    public void Mlp_Cuda_IsAsFastAsPyTorch() => AssertParity(RunCase("mlp", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpu")]
    public void Cnn_Cuda_DoesNotRegress() => AssertRatchet(RunCase("cnn", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpuTarget")]
    public void Cnn_Cuda_IsAsFastAsPyTorch() => AssertParity(RunCase("cnn", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpu")]
    public void Lstm_Cuda_DoesNotRegress() => AssertRatchet(RunCase("lstm", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpuTarget")]
    public void Lstm_Cuda_IsAsFastAsPyTorch() => AssertParity(RunCase("lstm", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpu")]
    public void Gru_Cuda_DoesNotRegress() => AssertRatchet(RunCase("gru", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpuTarget")]
    public void Gru_Cuda_IsAsFastAsPyTorch() => AssertParity(RunCase("gru", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpu")]
    public void Transformer_Cuda_DoesNotRegress() => AssertRatchet(RunCase("transformer", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpuTarget")]
    public void Transformer_Cuda_IsAsFastAsPyTorch() => AssertParity(RunCase("transformer", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpu")]
    public void Resnet18_Cuda_DoesNotRegress() => AssertRatchet(RunCase("resnet18", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpuTarget")]
    public void Resnet18_Cuda_IsAsFastAsPyTorch() => AssertParity(RunCase("resnet18", "cuda"));

    // #1549: the same networks with the forward and loss under FP16 autocast on both sides (AMP training), where the
    // FP16-accumulate GEMM, conv and flash-attention routes apply. Same ratchet and target as the FP32 cases.
    [SkippableFact]
    [Trait("Category", "PyTorchParityGpu")]
    public void CnnFp16_Cuda_DoesNotRegress() => AssertRatchet(RunCase("cnn-fp16", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpuTarget")]
    public void CnnFp16_Cuda_IsAsFastAsPyTorch() => AssertParity(RunCase("cnn-fp16", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpu")]
    public void TransformerFp16_Cuda_DoesNotRegress() => AssertRatchet(RunCase("transformer-fp16", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpuTarget")]
    public void TransformerFp16_Cuda_IsAsFastAsPyTorch() => AssertParity(RunCase("transformer-fp16", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpu")]
    public void Resnet18Fp16_Cuda_DoesNotRegress() => AssertRatchet(RunCase("resnet18-fp16", "cuda"));

    [SkippableFact]
    [Trait("Category", "PyTorchParityGpuTarget")]
    public void Resnet18Fp16_Cuda_IsAsFastAsPyTorch() => AssertParity(RunCase("resnet18-fp16", "cuda"));
}
#endif
