// Copyright (c) CrowdTrainer LLC. All rights reserved.
// The head-to-head's gated step ratio pairs the two sides within each round and takes the median over rounds, so one
// side's lone quiet (or loaded) round cannot decide the verdict.

#if NET5_0_OR_GREATER
using System;
using System.Collections.Generic;
using Xunit;

namespace AiDotNet.Tensors.Tests.Parity;

public class HeadToHeadStepRatioTests
{
    private static HeadToHeadNetworkHarness.SideResult Side(double minMs, double medianMs) =>
        new("side", "0", new Dictionary<string, HeadToHeadNetworkHarness.PhaseStats>(), Array.Empty<double>(), "best",
            new HeadToHeadNetworkHarness.PhaseStats(medianMs, 0.0, minMs, 1), Array.Empty<HeadToHeadNetworkHarness.ModeResult>());

    [Fact]
    public void ASingleRoundGatesOnItsMinOverMin()
    {
        var r = new HeadToHeadNetworkHarness.CaseResult("n", "cpu", "m", Side(2.0, 2.2), Side(1.0, 1.1));
        Assert.Equal(0.5, r.StepRatio, 12);
        Assert.Equal(r.UnpairedMinRatio, r.StepRatio, 12);
        Assert.Equal(new[] { 0.5 }, r.RoundStepRatios);
    }

    [Fact]
    public void OneSidesLoneQuietRoundDoesNotDecideTheRatio()
    {
        // Modelled on run 48004000634 (per-round data was not recorded): torch's fastest step came from one quiet round (0.369 ms) while
        // ours held 0.544 ms; median/median 0.991 puts torch's other rounds near 0.55 ms. Unpaired min/min reads 1.47x;
        // rounds like that read 1.47x, 0.99x and 1.00x.
        var roundRatios = new[] { 0.544 / 0.369, 0.544 / 0.550, 0.545 / 0.545 };
        var r = new HeadToHeadNetworkHarness.CaseResult("cnn-fp16", "cuda", "m", Side(0.369, 0.55), Side(0.544, 0.545), roundRatios);
        Assert.Equal(0.544 / 0.369, r.UnpairedMinRatio, 12);
        Assert.True(r.UnpairedMinRatio > 1.213 * 1.15, "unpaired min/min fails the recorded 3090 ratchet");
        Assert.Equal(1.0, r.StepRatio, 12);
        Assert.True(r.StepRatio <= 1.213 * 1.15, "the paired median passes it");
    }

    [Fact]
    public void ARegressionInEveryRoundIsStillCaught()
    {
        var roundRatios = new[] { 1.50, 1.45, 1.48 };
        var r = new HeadToHeadNetworkHarness.CaseResult("cnn", "cpu", "m", Side(1.0, 1.0), Side(1.45, 1.5), roundRatios);
        Assert.Equal(1.48, r.StepRatio, 12);
    }

    [Fact]
    public void AnEvenRoundCountTakesTheMeanOfTheMiddlePair() =>
        Assert.Equal(1.0, HeadToHeadNetworkHarness.MedianOf(new[] { 0.8, 1.2, 0.9, 1.1 }), 12);

    [Fact]
    public void NoRoundsIsRefused() =>
        Assert.Throws<ArgumentException>(() => HeadToHeadNetworkHarness.MedianOf(Array.Empty<double>()));
}
#endif
