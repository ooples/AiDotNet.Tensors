// The PyTorch runner's exit-3 stderr carries torch's own warnings ahead of its DEFERRED line; the skip reason must be
// that line, or the skip summary shows only the warnings (PR #1937's CUDA lane).
#if NET5_0_OR_GREATER
using Xunit;

namespace AiDotNet.Tensors.Tests.Parity;

public sealed class HeadToHeadRunnerTests
{
    [Fact]
    public void TheDeferralReasonIsTheRunnersDeferredLine()
    {
        string stderr = "C:\\torch\\backends\\__init__.py:46: UserWarning: Please use the new API settings to control TF32\r\n" +
                        "  self.setter(val)\r\n" +
                        "DEFERRED: torch.compile cannot run here (InductorError: RuntimeError: Compiler: cl is not found.).\r\n";
        Assert.Equal("torch.compile cannot run here (InductorError: RuntimeError: Compiler: cl is not found.).",
            HeadToHeadNetworkHarness.DeferralReason(stderr));
    }

    [Fact]
    public void WithoutADeferredLineTheWholeStderrIsTheReason() =>
        Assert.Equal("torch is broken", HeadToHeadNetworkHarness.DeferralReason("  torch is broken\n"));
}
#endif
