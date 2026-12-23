using System;
using System.Linq;
using System.Reflection;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// Whole-step CUDA-graph capture is ON by default for float compiled training on CUDA: after
/// <c>GraphWarmupSteps</c> eager steps the plan captures one step and replays it from then on. A replay is only
/// correct if it trains EXACTLY like the eager step it replaces, so the oracle is the same plan with capture disabled:
/// same initial weights, same batch, same optimizer — the per-step losses and the final weights must agree, and the
/// captured plan must really be replaying a graph (otherwise a silently failing capture would pass vacuously).
/// </summary>
/// <remarks>
/// Four defects stacked on this path, each found with this oracle (a 1024-3x1024-10 MLP trained through AiDotNet's
/// NeuralNetwork.Train on the GPU stopped learning after three steps; with capture disabled it trained):
/// <list type="number">
/// <item>The MSE loss is ReduceMean(...).Reshape([1]); the reshape dropped the device buffer, so copying the loss out
/// went through the host — a CUDA 900 inside the capture, so capture always failed.</item>
/// <item>A failed capture left the gradient accumulators bound to device buffers; the eager fallback zeroed only the
/// host arrays, so its in-place adds piled up on the device and the optimizer read host arrays that never got them.</item>
/// <item>The optimizer retired the captured graph after EVERY update, even when all parameters were updated on the
/// device — so the plan cycled warm-up, capture, destroy, and hit defect 2 on every cycle.</item>
/// <item>A replay never re-armed the loss tensor's host download, so every loss reported after capture was the
/// capture step's.</item>
/// </list>
/// </remarks>
[Collection("DirectGpuSerial")]
public class CompiledTrainingGraphStepParityTests : IDisposable
{
    private const int Batch = 32, Inputs = 24, Hidden = 48, Outputs = 6, Steps = 10;
    private readonly IEngine _prior = AiDotNetEngine.Current;
    private readonly ITestOutputHelper _output;

    public CompiledTrainingGraphStepParityTests(ITestOutputHelper output) => _output = output;

    public void Dispose() => AiDotNetEngine.Current = _prior;

    private static bool TryGpu(out DirectGpuTensorEngine? engine)
    {
        try
        {
            var candidate = new DirectGpuTensorEngine();
            if (!candidate.IsGpuAvailable) { candidate.Dispose(); engine = null; return false; }
            engine = candidate;
            return true;
        }
        catch (Exception ex) when (ex is PlatformNotSupportedException or DllNotFoundException) { engine = null; return false; }
    }

    private static Tensor<float> Rand(int[] shape, int seed, float scale)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        return t;
    }

    /// <summary>
    /// A different batch every step, written into the plan's persistent input and target through a host span - exactly
    /// how AiDotNet's compiled training step feeds each batch. A replayed graph must see it: with the target frozen at
    /// the capture step's batch, the model memorized that one batch (reported loss -> 0 while the real fit got worse).
    /// </summary>
    private static void FeedBatch(Tensor<float> x, Tensor<float> y, int step)
    {
        FeedInput(x, step);
        FeedTarget(y, step);
    }

    // A write through the escape-valve span bumps the version itself, as every in-place kernel does: a device-resident
    // tensor's version is what tells the engine (and the step I/O) its contents moved.
    private static void FeedInput(Tensor<float> x, int step)
    {
        Rand(x.Shape.ToArray(), 100 + step, 1f).AsSpan().CopyTo(x.AsWritableSpan());
        x.IncrementVersion();
    }

    private static void FeedTarget(Tensor<float> y, int step)
    {
        Rand(y.Shape.ToArray(), 200 + step, 1f).AsSpan().CopyTo(y.AsWritableSpan());
        y.IncrementVersion();
    }

    // The same batch FeedInput / FeedTarget write, produced on the device (x * 1 is exact) and copied into the plan's
    // input on the device, as a batch a model assembles on the GPU (a GAN's [real; fake] concatenation) arrives.
    private static void FeedOnDevice(DirectGpuTensorEngine gpu, Tensor<float> destination, int seed)
    {
        var onDevice = gpu.TensorMultiplyScalar(Rand(destination.Shape.ToArray(), seed, 1f), 1f);
        Assert.True(onDevice.IsGpuResident, "the device-produced batch is not GPU-resident");
        ((IEngine)gpu).TensorCopy(onDevice, destination);
    }

    private sealed class Run
    {
        public double[] Losses = Array.Empty<double>();
        public float[][] FinalWeights = Array.Empty<float[]>();
        public bool ReplayedAGraph;
        public string[] StepStates = Array.Empty<string>();
        public float[][] LastGradients = Array.Empty<float[]>();
        public float[][] WeightsBeforeNonFiniteStep = Array.Empty<float[]>();
        public float[][] WeightsAfterNonFiniteStep = Array.Empty<float[]>();
        public bool SkipReportedAtNonFiniteStep;
        public bool SkipReportedAfterNonFiniteStep;
        public int NonFiniteStepsSkipped;
        public int OptimizerStep;
        public bool UpdateCapturedInGraph;   // the optimizer update ran inside the step graph (step I/O)
        public double CapturedClipNorm = double.NaN;   // the clip bound the final graph's update applies (NaN: none captured)
        public AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy? CapturedClipPolicy;   // ... and its non-finite policy
        public AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy? ClipPolicyBeforeSwitch;   // the graph's policy at policyFromStep
        public GradientClipKind CapturedEachClip;   // the clip of each gradient on its own the final graph applies
        public bool UpdateCapturedBeforeClip;   // ... at the step before clipOnFromStep
        public int CheckpointStep;   // the step count an optimizer checkpoint (export / save) records
        public bool ReplayedParityGraphs;   // two step graphs alternated (the ping-pong SGD update)
        public float[][] WeightsAfterDispose = Array.Empty<float[]>();
        public int PoisonedSkippedCopies;   // clear-mask inputs whose replay staging was overwritten with NaN after the mask was submitted
        public int MixedMaskReplays;   // replays whose copy mask held some inputs but not all
        public long InputCopiesSkipped;   // replays' skipped input copies (unchanged inputs)
        public long ResidentCopiesSkipped;   // ... of device-resident inputs, on an unchanged version alone
        public long DeviceWrittenSkipped;   // ... of inputs a device copy had already written into the graph's buffer
        public bool ClobberedLossGradient;
        public bool CapturedUpdateBeforeOutsideStep;   // the update ran in the step graph when the outside step came
        public bool ParityGraphsBeforeOutsideStep;   // ... and two parity graphs alternated
        public bool ReleasedIntermediatePending;   // a forward intermediate held a download from a released buffer at retirement   // the loss gradient's device buffer was zeroed between replays
    }

    private static Run Train(DirectGpuTensorEngine gpu, bool capture, bool failCapture = false, bool composedMse = false, bool failInsideCapture = false, bool releasedInputBinding = false, bool retireGraphBeforeLastRead = false, bool releasedIntermediateDownload = false, bool droppedTargetBinding = false, int nonFiniteStep = -1, double maxGradNorm = 0, int clipOffFromStep = int.MaxValue, LrSchedule? schedule = null, OptimizerType optimizer = OptimizerType.Adam, int clipOnFromStep = int.MaxValue, bool pingPong = true, int feedEvery = 1, int feedTargetEvery = 0, bool poisonSkippedStaging = false, bool clobberLossGradient = false, bool residentInputs = false, int outsideAt = -1, bool deviceFeedOddSteps = false, AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy? clipPolicy = null, int policyFromStep = int.MaxValue, AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy policyThen = AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.LeaveUnscaled, GradientClipKind eachClip = GradientClipKind.None, double eachClipLimit = 0, int eachClipFromStep = 0)
    {
        var x = Rand([Batch, Inputs], 1, 1f);
        var y = Rand([Batch, Outputs], 2, 1f);
        // Device-owned data, as the head-to-head harness uploads its batch once.
        if (residentInputs) { x.Gpu(); y.Gpu(); }
        var w1 = Rand([Inputs, Hidden], 3, 0.3f);
        var b1 = new Tensor<float>([Hidden]);
        var w2 = Rand([Hidden, Outputs], 4, 0.3f);
        var b2 = new Tensor<float>([Outputs]);
        var parameters = new[] { w1, b1, w2, b2 };
        // Device-owned parameters, as AiDotNet's compiled step makes them before compiling.
        foreach (var p in parameters) p.Gpu();

        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var h = gpu.FusedLinear(x, w1, b1, FusedActivationType.ReLU);
            var pred = gpu.FusedLinear(h, w2, b2, FusedActivationType.None);
            if (composedMse)
            {
                // AiDotNet's MeanSquaredErrorLoss.ComputeTapeLoss: mean over all axes of (pred - y)^2.
                var diff = gpu.TensorSubtract(pred, y);
                gpu.ReduceMean(gpu.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
            }
            else
            {
                gpu.TensorMSELoss(pred, y);
            }
            plan = scope.CompileTraining(parameters);
        }

        using (plan)
        {
            var concrete = (CompiledTrainingPlan<float>)plan;
            if (!capture) concrete.DisableGraphStep();
            if (!pingPong) concrete.DisablePingPongForTesting();
            concrete.FailNextCaptureForTesting = failCapture;
            concrete.FailInsideNextCaptureForTesting = failInsideCapture;
            if (schedule is null) plan.ConfigureOptimizer(optimizer, learningRate: 1e-2f);
            else plan.ConfigureOptimizer(optimizer, schedule);
            plan.SetMaxGradNorm(maxGradNorm);
            if (clipPolicy is { } initialPolicy) concrete.SetNonFiniteGradientPolicy(initialPolicy);
            var losses = new double[Steps];
            float[][] lastGradients = Array.Empty<float[]>();
            var states = new string[Steps];
            var run = new Run();
            // After the mask is submitted the replay's slot is free (the replay that last read it has completed) and the
            // host writes no more of it: NaN in a clear-bit input's staging reaches training only if the prologue copies it.
            concrete.AfterStepIoMaskForTesting = (io, slot, mask) =>
            {
                uint all = io.InputCount >= 32 ? uint.MaxValue : (1u << io.InputCount) - 1;
                if (mask != 0 && mask != all) run.MixedMaskReplays++;
                if (!poisonSkippedStaging) return;
                for (int i = 0; i < io.InputCount; i++)
                {
                    if ((mask & (1u << i)) != 0) continue;
                    unsafe { new Span<float>((void*)io.InputStaging(i, slot), io.InputLength(i)).Fill(float.NaN); }
                    run.PoisonedSkippedCopies++;
                }
            };
            int targetEvery = feedTargetEvery > 0 ? feedTargetEvery : feedEvery;
            for (int s = 0; s < Steps; s++)
            {
                if (deviceFeedOddSteps && s % 2 == 1)
                {
                    // Odd steps copy the batch in on the device, even steps write it through the host: the replay must
                    // skip staging a device-written input and stage the next host-written one again.
                    FeedOnDevice(gpu, x, 100 + s);
                    FeedOnDevice(gpu, y, 200 + s);
                }
                else
                {
                    if (s % feedEvery == 0) FeedInput(x, s);
                    if (s % targetEvery == 0) FeedTarget(y, s);
                }
                if (s == clipOffFromStep) plan.SetMaxGradNorm(0);
                if (s == eachClipFromStep) concrete.SetGradientClip(eachClip, eachClipLimit);
                if (s == policyFromStep)
                {
                    run.ClipPolicyBeforeSwitch = CapturedClipPolicy(concrete);
                    concrete.SetNonFiniteGradientPolicy(policyThen);
                }
                if (s == clipOnFromStep)
                {
                    run.UpdateCapturedBeforeClip = typeof(CompiledTrainingPlan<float>)
                        .GetField("_capturedOptimizer", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(concrete) is not null;
                    plan.SetMaxGradNorm(0.5);
                }
                if (s == nonFiniteStep)
                {
                    // One non-finite input makes every gradient non-finite: the whole step must be discarded.
                    x.AsWritableSpan()[0] = float.NaN;
                    run.WeightsBeforeNonFiniteStep = parameters.Select(p => p.ToArray()).ToArray();
                }
                if (releasedInputBinding && s == 3)
                {
                    // An earlier eager step can leave an input bound to a buffer that is no longer its to use: released
                    // (zero handle - the capture path's refresh threw, and the catch disabled the whole-step graph) or,
                    // as here, returned to the pool with its handle intact, where refreshing the batch into it would
                    // write into whichever tensor rents it next.
                    var cb = (AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend)gpu.GetBackend()!;
                    var released = cb.AllocateBuffer(new float[y.Length]);
                    released.Dispose();
                    y._gpuBuffer = released;
                    y._gpuBackend = cb;
                }
                if (droppedTargetBinding && s == 6)
                {
                    // After capture and a few replays the target loses its device binding (anything that drops a
                    // tensor's device copy). The graph still reads the buffer it baked in; skipping the refresh because
                    // the tensor is unbound trained on the previous step's target.
                    y._gpuBuffer = null;
                    y._gpuBackend = null;
                    y._gpuBufferVersion = -1;
                }
                if (clobberLossGradient && s >= 5)
                {
                    // Zero the loss gradient's device buffer between replays: every replay must reseed it (the step I/O
                    // prologue does, in place of a copy node), or the backward starts from zero and nothing trains.
                    var dest = (Tensor<float>?)typeof(CompiledTrainingPlan<float>)
                        .GetField("_lossGradDest", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(concrete);
                    if (dest?._gpuBuffer is { } destBuffer && gpu.GetBackend() is { } backend)
                    {
                        gpu.SynchronizeStream();
                        backend.Fill(destBuffer, 0f, dest.Length);
                        backend.Synchronize();
                        run.ClobberedLossGradient = true;
                    }
                }
                // Reference loss from the exact host batch and pre-step weights: a mismatch message then says whether the
                // plan computed a wrong loss or reported one it never downloaded.
                // A device-fed step reads the same batch from its seeds: reading x and y would download the batch the
                // replay is meant to use in place.
                double reference = deviceFeedOddSteps && s % 2 == 1
                    ? CpuLoss(Rand(x.Shape.ToArray(), 100 + s, 1f), Rand(y.Shape.ToArray(), 200 + s, 1f), parameters, composedMse)
                    : CpuLoss(x, y, parameters, composedMse);
                if (s == outsideAt)
                {
                    run.CapturedUpdateBeforeOutsideStep = typeof(CompiledTrainingPlan<float>)
                        .GetField("_capturedOptimizer", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(concrete) is not null;
                    run.ParityGraphsBeforeOutsideStep = concrete.ReplaysParityGraphs;
                    losses[s] = ApplyOutsideStep(gpu, concrete, x, y, parameters, composedMse);
                    states[s] = $"outside cpuRef={reference:G6}";
                    continue;
                }
                var lossTensor = plan.Step();
                if (releasedIntermediateDownload && s == Steps - 1)
                {
                    // A forward intermediate whose pending download reads a device buffer the pool already took back,
                    // as an aliased output can be by the time the plan retires (TFT on the GPU): retiring must not
                    // materialize it, the next forward recomputes it.
                    var backend = gpu.GetBackend()!;
                    var lossOutput = typeof(CompiledTrainingPlan<float>)
                        .GetField("_lossOutput", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(concrete);
                    var steps = (CompiledStep<float>[])typeof(CompiledTrainingPlan<float>)
                        .GetField("_forwardSteps", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(concrete)!;
                    var intermediate = steps.Select(st => st.OutputBuffer)
                        .First(o => !ReferenceEquals(o, lossOutput) && o._gpuBuffer is not null);
                    // A GPU training trace records intermediates with deferred host storage: no array yet, so the
                    // download is keyed by the storage vector, as the plan's own aliasing registers it.
                    object key = (object?)intermediate.GetBackingArrayForCacheLookupUnsafe() ?? intermediate.DataVector;
                    var released = backend.AllocateBuffer(new float[intermediate.Length]);
                    AiDotNet.Tensors.Helpers.HostSync.Register(key, k =>
                        System.Array.Copy(backend.DownloadBuffer(released),
                            k as float[] ?? ((VectorBase<float>)k).GetBackingArrayIdentity()!, intermediate.Length));
                    released.Dispose();
                    run.ReleasedIntermediatePending = AiDotNet.Tensors.Helpers.HostSync.IsPending(key);
                }
                if ((retireGraphBeforeLastRead || releasedIntermediateDownload) && s == Steps - 1)
                {
                    // Retire the replayed graph BEFORE anything reads this step's results, as ConfigureOptimizer,
                    // EnableFrozenWeightOptimizations and Dispose do: the rollback must land the device results on
                    // the host, not discard them.
                    concrete.DisableGraphStep();
                }
                states[s] = $"resident={lossTensor.IsGpuResident} pending={lossTensor.HasPendingGpuData} cpuRef={reference:G6}";
                losses[s] = lossTensor.ToArray()[0];
                if (s == Steps - 1) lastGradients = plan.Gradients.Select(g => g.ToArray()).ToArray();
                if (s == nonFiniteStep)
                {
                    run.WeightsAfterNonFiniteStep = parameters.Select(p => p.ToArray()).ToArray();
                    run.SkipReportedAtNonFiniteStep = plan.LastStepSkippedNonFiniteGradients;
                }
                if (nonFiniteStep >= 0 && s == nonFiniteStep + 1) run.SkipReportedAfterNonFiniteStep = plan.LastStepSkippedNonFiniteGradients;
            }
            var exec = (IntPtr)typeof(CompiledTrainingPlan<float>)
                .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(concrete)!;
            run.Losses = losses;
            run.FinalWeights = parameters.Select(p => p.ToArray()).ToArray();
            run.ReplayedAGraph = exec != IntPtr.Zero || retireGraphBeforeLastRead || releasedIntermediateDownload;
            run.LastGradients = lastGradients;
            run.StepStates = states;
            // Read before anything else resolves the plan's step count: a checkpoint must resolve it itself.
            run.CheckpointStep = concrete.CaptureFusedOptimizerCheckpoint()?.OptimizerStep ?? -1;
            run.NonFiniteStepsSkipped = plan.NonFiniteStepsSkipped;
            run.OptimizerStep = concrete.OptimizerStep;
            var capturedOptimizer = typeof(CompiledTrainingPlan<float>)
                .GetField("_capturedOptimizer", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(concrete);
            run.UpdateCapturedInGraph = capturedOptimizer is not null;
            if (capturedOptimizer is not null)
                run.CapturedClipNorm = (double)capturedOptimizer.GetType().GetProperty("ClipNorm")!.GetValue(capturedOptimizer)!;
            if (capturedOptimizer is not null)
                run.CapturedEachClip = (GradientClipKind)capturedOptimizer.GetType().GetProperty("EachClipKind")!.GetValue(capturedOptimizer)!;
            run.CapturedClipPolicy = CapturedClipPolicy(concrete);
            run.ReplayedParityGraphs = concrete.ReplaysParityGraphs;
            run.InputCopiesSkipped = concrete.StepIoInputCopiesSkipped;
            run.ResidentCopiesSkipped = concrete.StepIoResidentCopiesSkipped;
            run.DeviceWrittenSkipped = concrete.StepIoDeviceWrittenInputsSkipped;
            plan.Dispose();
            run.WeightsAfterDispose = parameters.Select(p => p.ToArray()).ToArray();
            return run;
        }
    }

    // One step the plan does not replay: the eager tape's gradients of the same loss, handed to the plan's optimizer
    // (TryApplyGradients), as AiDotNet does for an objective that reads its own forward on the host. Returns the loss.
    private static double ApplyOutsideStep(DirectGpuTensorEngine gpu, CompiledTrainingPlan<float> plan, Tensor<float> x,
        Tensor<float> y, Tensor<float>[] parameters, bool composedMse)
    {
        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<float>();
        var h = gpu.FusedLinear(x, parameters[0], parameters[1], FusedActivationType.ReLU);
        var pred = gpu.FusedLinear(h, parameters[2], parameters[3], FusedActivationType.None);
        Tensor<float> loss;
        if (composedMse)
        {
            var diff = gpu.TensorSubtract(pred, y);
            loss = gpu.ReduceMean(gpu.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
        }
        else
        {
            loss = gpu.TensorMSELoss(pred, y);
        }
        var gradients = tape.ComputeGradients(loss, parameters);
        double value = loss.ToArray()[0];
        Assert.True(plan.TryApplyGradients(gradients), "the plan has no optimizer to apply the outside step");
        return value;
    }

    /// <summary>
    /// A step the plan cannot replay, after it has replayed its captured update: the outside update must start from the
    /// current weights and step count. The captured update kept both on the device (the weights in the second buffer set
    /// after an odd number of ping-pong replays, the count in the step I/O), while the outside update ran the eager
    /// optimizer on the plan's own buffers and its host step count: it updated stale weights the next replay ignored,
    /// and the next resolve of the device count dropped its step (wrong Adam bias correction and schedule position).
    /// The oracle is the same schedule with capture off.
    /// </summary>
    [SkippableTheory]
    [InlineData(OptimizerType.SGD, 6)]
    [InlineData(OptimizerType.SGD, 7)]
    [InlineData(OptimizerType.Adam, 6)]
    [InlineData(OptimizerType.Adam, 7)]
    public void An_outside_step_after_captured_updates_continues_from_the_current_weights_and_step(
        OptimizerType optimizer, int outsideAt)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var schedule = LrSchedule.Cosine(0.05, Steps, 1e-3);
            var eager = Train(gpu, capture: false, schedule: schedule, optimizer: optimizer, outsideAt: outsideAt);
            var captured = Train(gpu, capture: true, schedule: schedule, optimizer: optimizer, outsideAt: outsideAt);
            Assert.True(captured.CapturedUpdateBeforeOutsideStep, "the update was not in the step graph before the outside step");
            if (optimizer == OptimizerType.SGD && Environment.GetEnvironmentVariable("AIDOTNET_SGD_PINGPONG") != "0")
                Assert.True(captured.ParityGraphsBeforeOutsideStep, "the ping-pong graphs were not alternating");
            Assert.Equal(eager.OptimizerStep, captured.OptimizerStep);
            Assert.Equal(Steps, captured.OptimizerStep);
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6} ({captured.StepStates[s]})");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// Two compiled plans training the SAME parameters (one per batch shape, as a trainer compiles for a last partial
    /// batch): a ping-pong plan binds them to its private second buffers on odd replays, so the other plan must make
    /// it yield before resolving their device buffers, and both then update in place. Interleaving their steps must
    /// train bit for bit like the same schedule with both plans in place from the start.
    /// </summary>
    [SkippableFact]
    public void Two_plans_sharing_parameters_train_like_both_in_place()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_SGD_PINGPONG") == "0",
                "The ping-pong update is disabled for this process.");

            var (oracleWeights, oracleLosses, _, _) = TrainSharedPlans(gpu, pingPong: false);
            var (weights, losses, firstEngaged, firstYielded) = TrainSharedPlans(gpu, pingPong: true);
            Assert.True(firstEngaged, "the first plan never alternated two step graphs before the second plan stepped");
            Assert.Equal(oracleLosses, losses);
            for (int p = 0; p < oracleWeights.Length; p++) Assert.Equal(oracleWeights[p], weights[p]);
            Assert.True(firstYielded, "the first plan still alternates graphs on parameters another plan trains");
        }
    }

    private static (float[][] Weights, double[] Losses, bool FirstEngaged, bool FirstYielded) TrainSharedPlans(
        DirectGpuTensorEngine gpu, bool pingPong)
    {
        var w1 = Rand([Inputs, Hidden], 3, 0.3f);
        var b1 = new Tensor<float>([Hidden]);
        var w2 = Rand([Hidden, Outputs], 4, 0.3f);
        var b2 = new Tensor<float>([Outputs]);
        var parameters = new[] { w1, b1, w2, b2 };
        foreach (var p in parameters) p.Gpu();
        (ICompiledTrainingPlan<float> Plan, Tensor<float> X, Tensor<float> Y) Compile(int batch)
        {
            var x = Rand([batch, Inputs], 1, 1f);
            var y = Rand([batch, Outputs], 2, 1f);
            using var scope = GraphMode.EnableTraining(parameters);
            var h = gpu.FusedLinear(x, w1, b1, FusedActivationType.ReLU);
            var pred = gpu.FusedLinear(h, w2, b2, FusedActivationType.None);
            gpu.TensorMSELoss(pred, y);
            var plan = scope.CompileTraining(parameters);
            if (!pingPong) ((CompiledTrainingPlan<float>)plan).DisablePingPongForTesting();
            plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 5e-2f);
            return (plan, x, y);
        }

        var first = Compile(Batch);
        var losses = new System.Collections.Generic.List<double>();
        bool engaged = false;
        for (int s = 0; s < 8; s++)   // warm-up, capture and an odd number of replays: the weights sit in the second set
        {
            FeedBatch(first.X, first.Y, s);
            losses.Add(first.Plan.Step().ToArray()[0]);
        }
        engaged = ((CompiledTrainingPlan<float>)first.Plan).ReplaysParityGraphs;
        var second = Compile(8);   // configured while the first plan's parameters are bound to its second buffers
        for (int s = 8; s < 20; s++)
        {
            var (plan, x, y) = s % 3 == 2 ? second : first;
            FeedBatch(x, y, s);
            losses.Add(plan.Step().ToArray()[0]);
        }
        bool yielded = !((CompiledTrainingPlan<float>)first.Plan).ReplaysParityGraphs;
        // The first plan goes; the second keeps training the parameters on whatever buffers it resolved.
        first.Plan.Dispose();
        for (int s = 20; s < 26; s++)
        {
            FeedBatch(second.X, second.Y, s);
            losses.Add(second.Plan.Step().ToArray()[0]);
        }
        var weights = parameters.Select(p => p.ToArray()).ToArray();
        second.Plan.Dispose();
        return (weights, losses.ToArray(), engaged, yielded);
    }

    /// <summary>
    /// The captured SGD update writes the new weights into a second buffer set and two step graphs alternate (one
    /// reads set A and writes B, the other the reverse), so one pass over the gradients both updates and takes their
    /// finiteness reduction. It must train bit for bit like the in-place update: the same arithmetic per element, a
    /// non-finite step undone on either parity, the current weights readable between steps, and back in the plan's own
    /// buffers once the graphs go (an odd replay count leaves them in the second set).
    /// </summary>
    [SkippableTheory]
    [InlineData(-1)]
    [InlineData(6)]
    [InlineData(7)]
    public void Ping_pong_sgd_trains_bit_for_bit_like_the_in_place_update(int nonFiniteStep)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_SGD_PINGPONG") == "0",
                "The ping-pong update is disabled for this process.");

            var schedule = LrSchedule.Cosine(0.1, Steps, 1e-3);
            var inPlace = Train(gpu, capture: true, schedule: schedule, optimizer: OptimizerType.SGD, nonFiniteStep: nonFiniteStep, pingPong: false);
            var pingPong = Train(gpu, capture: true, schedule: schedule, optimizer: OptimizerType.SGD, nonFiniteStep: nonFiniteStep);
            Assert.True(inPlace.UpdateCapturedInGraph && pingPong.UpdateCapturedInGraph, "the update was not captured into the graph");
            Assert.False(inPlace.ReplayedParityGraphs, "the in-place oracle alternated graphs");
            Assert.True(pingPong.ReplayedParityGraphs, "the ping-pong plan did not alternate two step graphs");
            int expectedSkips = nonFiniteStep >= 0 ? 1 : 0;
            Assert.Equal(expectedSkips, inPlace.NonFiniteStepsSkipped);
            Assert.Equal(expectedSkips, pingPong.NonFiniteStepsSkipped);
            if (nonFiniteStep >= 0)
                Assert.True(pingPong.SkipReportedAtNonFiniteStep && inPlace.SkipReportedAtNonFiniteStep,
                    "the non-finite step was not reported as skipped");
            Assert.Equal(inPlace.OptimizerStep, pingPong.OptimizerStep);
            for (int s = 0; s < Steps; s++)
                if (s != nonFiniteStep)
                    Assert.Equal(inPlace.Losses[s], pingPong.Losses[s]);
            if (nonFiniteStep >= 0)
                for (int p = 0; p < pingPong.WeightsBeforeNonFiniteStep.Length; p++)
                    Assert.Equal(pingPong.WeightsBeforeNonFiniteStep[p], pingPong.WeightsAfterNonFiniteStep[p]);
            for (int p = 0; p < inPlace.FinalWeights.Length; p++)
            {
                Assert.Equal(inPlace.FinalWeights[p], pingPong.FinalWeights[p]);
                Assert.Equal(pingPong.FinalWeights[p], pingPong.WeightsAfterDispose[p]);
            }
        }
    }

    [SkippableFact]
    public void A_captured_step_trains_exactly_like_the_eager_step()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false);
            var captured = Train(gpu, capture: true);
            Assert.True(captured.UpdateCapturedInGraph, "the replayed graph does not run the optimizer update (step I/O)");
            _output.WriteLine("eager    " + string.Join(" ", eager.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("captured " + string.Join(" ", captured.Losses.Select(l => l.ToString("G6"))));

            // The eager plan must actually learn, or agreeing with it proves nothing.
            Assert.True(eager.Losses.Skip(Steps / 2).Average() < eager.Losses.Take(Steps / 2).Average(), "the eager reference did not learn");
            Assert.False(eager.ReplayedAGraph, "the eager reference captured a graph");
            // A capture that fails falls back to eager and would agree trivially.
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");

            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6} (captured {captured.StepStates[s]}, eager {eager.StepStates[s]})");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// A plan whose first op is an embedding gather refreshes the gather's indices before each replay, and must refresh
    /// every other caller-fed tensor too. It did not: the embedding branch skipped the target, so every replay trained
    /// on the capture step's labels (an LM's reported loss fell below the eager run's while its validation CE stayed at
    /// the untrained level). Both index forms an LM feeds - int ids and float ids - must train exactly like eager.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void An_embedding_first_plan_replays_each_steps_target(bool floatIndices)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = TrainEmbeddingFirst(gpu, capture: false, floatIndices);
            var captured = TrainEmbeddingFirst(gpu, capture: true, floatIndices);
            // Ground truth: the same plan on the CPU engine. Both GPU arms once agreed with each other while both read
            // stale ids (the host gather left the output's device copy from the previous step looking current).
            var prior = AiDotNetEngine.Current;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            var truth = TrainEmbeddingFirst(cpu, capture: false, floatIndices);
            AiDotNetEngine.Current = prior;
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(truth.Losses[s] - eager.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(truth.Losses[s])),
                    $"step {s}: GPU plan loss {eager.Losses[s]:G6} != CPU plan {truth.Losses[s]:G6}");
            _output.WriteLine("eager    " + string.Join(" ", eager.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("captured " + string.Join(" ", captured.Losses.Select(l => l.ToString("G6"))));
            Assert.False(eager.Replayed, "the eager reference captured a graph");
            Assert.True(captured.Replayed, "the captured plan is not replaying a graph after warm-up");
            // Positive control: the targets differ step to step, so a replay of one step's target changes the losses.
            Assert.True(eager.Losses.Distinct().Count() == Steps, "the eager losses repeat; the comparison would be vacuous");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.Weights.Length; p++)
                for (int i = 0; i < eager.Weights[p].Length; i++)
                    Assert.True(Math.Abs(eager.Weights[p][i] - captured.Weights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.Weights[p][i]} != eager {eager.Weights[p][i]}");
        }
    }

    private static (double[] Losses, float[][] Weights, bool Replayed) TrainEmbeddingFirst(IEngine gpu, bool capture, bool floatIndices)
    {
        const int vocab = 40;
        var ids = new Tensor<int>([Batch]);
        var floatIds = new Tensor<float>([Batch]);
        var y = Rand([Batch, Outputs], 2, 1f);
        var table = Rand([vocab, Inputs], 5, 0.5f);
        var w1 = Rand([Inputs, Hidden], 3, 0.3f);
        var b1 = new Tensor<float>([Hidden]);
        var w2 = Rand([Hidden, Outputs], 4, 0.3f);
        var b2 = new Tensor<float>([Outputs]);
        var parameters = new[] { table, w1, b1, w2, b2 };
        if (gpu is DirectGpuTensorEngine) foreach (var p in parameters) p.Gpu();

        void Feed(int step)
        {
            var rng = new Random(300 + step);
            var idSpan = ids.AsWritableSpan();
            var floatSpan = floatIds.AsWritableSpan();
            for (int i = 0; i < Batch; i++) { idSpan[i] = rng.Next(vocab); floatSpan[i] = idSpan[i]; }
            ids.IncrementVersion();
            floatIds.IncrementVersion();
            FeedTarget(y, step);
        }

        ICompiledTrainingPlan<float> plan;
        Feed(0);
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var x = floatIndices ? gpu.TensorEmbeddingLookupFromFloatIndices(table, floatIds) : gpu.TensorEmbeddingLookup<float, int>(table, ids);
            var h = gpu.FusedLinear(x, w1, b1, FusedActivationType.ReLU);
            var pred = gpu.FusedLinear(h, w2, b2, FusedActivationType.None);
            gpu.TensorMSELoss(pred, y);
            plan = scope.CompileTraining(parameters);
        }
        using (plan)
        {
            var concrete = (CompiledTrainingPlan<float>)plan;
            if (!capture) concrete.DisableGraphStep();
            plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
            var losses = new double[Steps];
            for (int s = 0; s < Steps; s++)
            {
                if (s > 0) Feed(s);
                losses[s] = plan.Step().ToArray()[0];
            }
            var execField = typeof(CompiledTrainingPlan<float>)
                .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)
                ?? throw new InvalidOperationException("_stepGraphExec field not found.");
            var exec = execField.GetValue(concrete) is IntPtr handle ? handle : IntPtr.Zero;
            return (losses, parameters.Select(p => p.ToArray()).ToArray(), exec != IntPtr.Zero);
        }
    }

    /// <summary>
    /// Two embedding lookups of the same size in one plan (a token and a position table, say) must each scatter their
    /// gradient through their OWN ids. The resident path kept one engine-wide device index buffer: the second lookup's
    /// upload overwrote the first's ids, so the first table's gradient landed on the second lookup's rows, and a replay
    /// refreshed only the last lookup registered. The ground truth is the same plan on the CPU engine.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void Two_embedding_lookups_of_one_size_each_train_through_their_own_ids(bool floatIndices, bool capture)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            if (capture)
            {
                Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                    "Whole-step graph capture is CUDA-only.");
                Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                    "Graph capture is disabled for this process.");
            }

            var onGpu = TrainTwoEmbeddings(gpu, capture, floatIndices);
            var prior = AiDotNetEngine.Current;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            var truth = TrainTwoEmbeddings(cpu, capture: false, floatIndices);
            AiDotNetEngine.Current = prior;
            if (capture) Assert.True(onGpu.Replayed, "the captured plan is not replaying a graph after warm-up");
            Assert.True(truth.Losses.Distinct().Count() == Steps, "the CPU losses repeat; the comparison would be vacuous");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(truth.Losses[s] - onGpu.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(truth.Losses[s])),
                    $"step {s}: GPU plan loss {onGpu.Losses[s]:G6} != CPU plan {truth.Losses[s]:G6}");
            for (int p = 0; p < truth.Weights.Length; p++)
                for (int i = 0; i < truth.Weights[p].Length; i++)
                    Assert.True(Math.Abs(truth.Weights[p][i] - onGpu.Weights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: GPU {onGpu.Weights[p][i]} != CPU {truth.Weights[p][i]}");
            // A host read of a gathered embedding after each eager step: the device gather bound its output without
            // arming the download, so the host saw the previous step's rows. (A replayed graph runs no gather op.)
            if (!capture)
                for (int s = 0; s < Steps; s++)
                    for (int i = 0; i < truth.Gathered[s].Length; i++)
                        Assert.True(Math.Abs(truth.Gathered[s][i] - onGpu.Gathered[s][i]) <= 1e-5f,
                            $"step {s}: gathered[{i}] read {onGpu.Gathered[s][i]} on the host, CPU {truth.Gathered[s][i]}");
        }
    }

    /// <summary>
    /// The host staging array was shared by every lookup and only grew: after a larger lookup it was longer than a
    /// smaller lookup's index buffer, and uploading it whole threw.
    /// </summary>
    [SkippableFact]
    public void A_smaller_embedding_lookup_after_a_larger_one_uploads_its_indices()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            var larger = new Tensor<int>(new[] { 0, 1, 2, 3, 4, 5, 6, 7 }, new[] { 8 });
            var smaller = new Tensor<int>(new[] { 2, 0, 1 }, new[] { 3 });
            object largerKey = new object(), smallerKey = new object();
            gpu.UploadEmbeddingIndices(larger, 8, largerKey);
            gpu.UploadEmbeddingIndices(smaller, 3, smallerKey);
            var slot = gpu.GetEmbeddingIndexSlot(smallerKey);
            Assert.Equal(3, slot.Capacity);
            Assert.Equal(new[] { 2, 0, 1 }, slot.Host);
            GC.KeepAlive(largerKey);
        }
    }

    private static (double[] Losses, float[][] Weights, bool Replayed, float[][] Gathered) TrainTwoEmbeddings(IEngine engine, bool capture, bool floatIndices)
    {
        const int vocab = 40;
        var idsA = new Tensor<int>([Batch]);
        var idsB = new Tensor<int>([Batch]);
        var floatIdsA = new Tensor<float>([Batch]);
        var floatIdsB = new Tensor<float>([Batch]);
        var y = Rand([Batch, Outputs], 2, 1f);
        var tableA = Rand([vocab, Inputs], 5, 0.5f);
        var tableB = Rand([vocab, Inputs], 6, 0.5f);
        var w1 = Rand([Inputs, Hidden], 3, 0.3f);
        var b1 = new Tensor<float>([Hidden]);
        var w2 = Rand([Hidden, Outputs], 4, 0.3f);
        var b2 = new Tensor<float>([Outputs]);
        var parameters = new[] { tableA, tableB, w1, b1, w2, b2 };
        if (engine is DirectGpuTensorEngine) foreach (var p in parameters) p.Gpu();

        void Feed(int step)
        {
            // Disjoint id ranges, so a gradient scattered through the other lookup's ids lands on rows this table
            // never gathered.
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(500 + step);
            var a = idsA.AsWritableSpan();
            var b = idsB.AsWritableSpan();
            var fa = floatIdsA.AsWritableSpan();
            var fb = floatIdsB.AsWritableSpan();
            for (int i = 0; i < Batch; i++)
            {
                a[i] = rng.Next(vocab / 2);
                b[i] = (vocab / 2) + rng.Next(vocab / 2);
                fa[i] = a[i];
                fb[i] = b[i];
            }
            idsA.IncrementVersion();
            idsB.IncrementVersion();
            floatIdsA.IncrementVersion();
            floatIdsB.IncrementVersion();
            FeedTarget(y, step);
        }

        ICompiledTrainingPlan<float> plan;
        Tensor<float> gatheredA;
        Feed(0);
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var xa = floatIndices ? engine.TensorEmbeddingLookupFromFloatIndices(tableA, floatIdsA) : engine.TensorEmbeddingLookup<float, int>(tableA, idsA);
            var xb = floatIndices ? engine.TensorEmbeddingLookupFromFloatIndices(tableB, floatIdsB) : engine.TensorEmbeddingLookup<float, int>(tableB, idsB);
            gatheredA = xa;
            AiDotNet.Tensors.Engines.Autodiff.GradientRecording.RetainOutput(xa);
            var x = engine.TensorAdd(xa, xb);
            var h = engine.FusedLinear(x, w1, b1, FusedActivationType.ReLU);
            var pred = engine.FusedLinear(h, w2, b2, FusedActivationType.None);
            engine.TensorMSELoss(pred, y);
            plan = scope.CompileTraining(parameters);
        }
        using (plan)
        {
            var concrete = (CompiledTrainingPlan<float>)plan;
            if (!capture) concrete.DisableGraphStep();
            plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 5e-2f);
            var losses = new double[Steps];
            var gathered = new float[Steps][];
            for (int s = 0; s < Steps; s++)
            {
                if (s > 0) Feed(s);
                losses[s] = plan.Step().ToArray()[0];
                gathered[s] = gatheredA.ToArray();
            }
            var execField = typeof(CompiledTrainingPlan<float>)
                .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)
                ?? throw new InvalidOperationException("_stepGraphExec field not found.");
            var exec = execField.GetValue(concrete) is IntPtr handle ? handle : IntPtr.Zero;
            return (losses, parameters.Select(p => p.ToArray()).ToArray(), exec != IntPtr.Zero, gathered);
        }
    }

    /// <summary>
    /// Index selects through host <c>Tensor&lt;int&gt;</c> ids - a constant id table, and ids the caller rewrites every
    /// step - must train like the CPU plan, eager and captured. Each call uploaded its host ids into a fresh device
    /// buffer, an allocation and synchronous copy a capture cannot contain, so the op fell back to the host path, whose
    /// read of its device-resident input aborted the capture.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, false, false)]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    [InlineData(true, true, false)]
    [InlineData(false, true, true)]
    [InlineData(true, true, true)]
    public void Index_selects_through_host_ids_train_like_the_cpu_plan(bool capture, bool residentIds, bool viewIds)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(capture && Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            // residentIds: the ids live on the device (Gpu()) and each step's batch is written on the host.
            // viewIds: the fed ids are an offset view of a larger tensor, written through its base.
            var run = TrainHostIdSelects(gpu, capture, residentIds, viewIds);
            var prior = AiDotNetEngine.Current;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            var truth = TrainHostIdSelects(cpu, capture: false, residentIds: false, viewIds);
            AiDotNetEngine.Current = prior;
            _output.WriteLine("cpu " + string.Join(" ", truth.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("gpu " + string.Join(" ", run.Losses.Select(l => l.ToString("G6"))));
            Assert.True(truth.Losses.Distinct().Count() == Steps, "the losses repeat; the comparison would be vacuous");
            if (capture) Assert.True(run.Replayed, "the captured plan is not replaying a graph after warm-up");
            if (capture)
            {
                // Every step after the capture replays the graph, and the capture made no host transfer (a download or
                // an upload inside it aborts the capture; the host path's read of a device input was such a download).
                Assert.True(run.Replays >= Steps - 4, $"only {run.Replays} graph replays in {Steps} steps");
                Assert.Equal(0, run.CaptureHostTransfers);
            }
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(truth.Losses[s] - run.Losses[s]) <= 1e-4 * Math.Max(1, Math.Abs(truth.Losses[s])),
                    $"step {s}: GPU plan loss {run.Losses[s]:G6} != CPU plan {truth.Losses[s]:G6}");
            for (int p = 0; p < truth.Weights.Length; p++)
                for (int i = 0; i < truth.Weights[p].Length; i++)
                    Assert.True(Math.Abs(truth.Weights[p][i] - run.Weights[p][i]) <= 1e-4f,
                        $"param {p}[{i}]: GPU {run.Weights[p][i]} != CPU {truth.Weights[p][i]}");
        }
    }

    /// <summary>
    /// A fused linear cross-entropy whose host <c>Tensor&lt;int&gt;</c> labels the caller rewrites every step must train
    /// like the CPU plan, eager and captured. The GPU op refused a capture with host-backed labels (the upload would
    /// be replayed as the captured batch's labels), so a language-model step never replayed as one graph; it now reads
    /// the labels' per-replay device copy in the forward and in the backward.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void A_fused_cross_entropy_over_fed_labels_trains_like_the_cpu_plan(bool capture, bool residentLabels)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(capture && Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            // residentLabels: the labels live on the device and each step's batch is written on the host; a replay reads
            // their own buffer, so a stale buffer would train on the first batch's labels.
            var run = TrainFusedCrossEntropy(gpu, capture, badLabelAtStep: -1, residentLabels);
            var prior = AiDotNetEngine.Current;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            var truth = TrainFusedCrossEntropy(cpu, capture: false, badLabelAtStep: -1);
            AiDotNetEngine.Current = prior;
            _output.WriteLine("cpu " + string.Join(" ", truth.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("gpu " + string.Join(" ", run.Losses.Select(l => l.ToString("G6"))));
            Assert.True(truth.Losses.Distinct().Count() == Steps, "the losses repeat; the comparison would be vacuous");
            if (capture) Assert.True(run.Replayed, "the captured plan is not replaying a graph after warm-up");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(truth.Losses[s] - run.Losses[s]) <= 1e-4 * Math.Max(1, Math.Abs(truth.Losses[s])),
                    $"step {s}: GPU plan loss {run.Losses[s]:G6} != CPU plan {truth.Losses[s]:G6}");
            for (int p = 0; p < truth.Weights.Length; p++)
                for (int i = 0; i < truth.Weights[p].Length; i++)
                    Assert.True(Math.Abs(truth.Weights[p][i] - run.Weights[p][i]) <= 1e-4f,
                        $"param {p}[{i}]: GPU {run.Weights[p][i]} != CPU {truth.Weights[p][i]}");
        }
    }

    /// <summary>
    /// A captured replay cannot check its labels on the device, so the labels' device copy checks them on the host
    /// when it uploads them before the replay: an out-of-range label is rejected as an eager call rejects it, not
    /// turned into a wrong loss.
    /// </summary>
    [SkippableFact]
    public void A_captured_fused_cross_entropy_rejects_an_out_of_range_fed_label()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            Assert.ThrowsAny<ArgumentOutOfRangeException>(() => TrainFusedCrossEntropy(gpu, capture: true, badLabelAtStep: Steps - 1));
        }
    }

    [SkippableTheory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void A_resident_out_of_range_label_is_caught_on_the_device_and_the_plan_recovers(bool capture, bool repairGradients)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            if (capture)
            {
                Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                    "Whole-step graph capture is CUDA-only.");
                Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                    "Graph capture is disabled for this process.");
            }
            const int vocab = 24;
            var labels = new Tensor<int>([Batch]);
            var x = Rand([Batch, Inputs], 1, 1f);
            var w = Rand([Inputs, Inputs], 4, 0.3f);
            var head = Rand([Inputs, vocab], 5, 0.3f);
            var bias = Rand([vocab], 6, 0.1f);
            var parameters = new[] { w, head, bias };
            foreach (var t in parameters) t.Gpu();
            void Feed(int step, bool bad)
            {
                var rng = new Random(900 + step);
                for (int i = 0; i < Batch; i++) labels.SetFlat(i, bad && i == 0 ? vocab : rng.Next(vocab));
                labels.MarkModified();
            }
            Feed(0, bad: false);
            labels.Gpu();
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var h = gpu.TensorTanh(gpu.TensorMatMul(x, w));
                gpu.FusedLinearCrossEntropyWithLogits(h, head, bias, labels);
                plan = scope.CompileTraining(parameters);
            }
            using (plan)
            {
                if (!capture && plan is CompiledTrainingPlan<float> concrete) concrete.DisableGraphStep();
                plan.ConfigureOptimizer(OptimizerType.AdamW, learningRate: 1e-2f, weightDecay: 0.1f);
                if (repairGradients)
                {
                    var configured = (CompiledTrainingPlan<float>)plan;
                    configured.SetMaxGradNorm(1.0);
                    configured.SetNonFiniteGradientPolicy(AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.ZeroNonFinite);
                }
                for (int s = 0; s < Steps; s++)
                {
                    if (s > 0) Feed(s, bad: false);
                    plan.Step();
                }
                if (capture)
                {
                    AssertGraphCaptured((CompiledTrainingPlan<float>)plan);
                    // The update runs inside the graph, so the bad label must be stopped by the captured update's gate.
                    Assert.NotNull(TestRequire.NotNull(typeof(CompiledTrainingPlan<float>)
                        .GetField("_capturedOptimizer", BindingFlags.NonPublic | BindingFlags.Instance), "the _capturedOptimizer field").GetValue(plan));
                }
                var beforeBad = parameters.Select(p => p.ToArray()).ToArray();
                int acceptedBefore = ((CompiledTrainingPlan<float>)plan).OptimizerStep;
                Feed(Steps, bad: true);
                var caught = Assert.ThrowsAny<ArgumentOutOfRangeException>(() => plan.Step());
                Assert.Equal(acceptedBefore, ((CompiledTrainingPlan<float>)plan).OptimizerStep);
                for (int p = 0; p < parameters.Length; p++)
                    Assert.Equal(beforeBad[p], parameters[p].ToArray());
                Assert.NotNull(caught);
                // Detected on the device, not by a host-side check of the uploaded ids.
                Assert.DoesNotContain("out of bounds for vocabulary", caught!.Message);
                // Recovery: good batches step without rethrowing the old count.
                for (int s = Steps + 2; s < Steps + 5; s++)
                {
                    Feed(s, bad: false);
                    var loss = plan.Step().ToArray()[0];
                    Assert.True(!float.IsNaN(loss) && !float.IsInfinity(loss), $"step {s} loss {loss}");
                }
            }
        }
    }

    /// <summary>
    /// A step whose loss is a fused cross-entropy captures its optimizer update (clip included) with the step, as any
    /// other step does: the update reads the cross-entropy's device label-error word as a gate, so a bad label still
    /// applies nothing (A_resident_out_of_range_label_is_caught_on_the_device_and_the_plan_recovers). It used to keep
    /// the update out of the graph, run after every replay with a blocking label read before it.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, 0.0)]
    [InlineData(true, 0.0)]
    [InlineData(false, 0.5)]
    [InlineData(true, 0.5)]
    public void A_fused_cross_entropy_step_captures_its_update_and_trains_like_the_eager_step(bool residentLabels, double clip)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(TryCudaCapture(gpu), "Whole-step graph capture is CUDA-only.");
            (double[] Losses, float[][] Weights, bool UpdateCaptured, int OptimizerStep) Run(bool capture)
            {
                const int vocab = 24;
                var labels = new Tensor<int>([Batch]);
                var x = Rand([Batch, Inputs], 1, 1f);
                var w = Rand([Inputs, Inputs], 4, 0.3f);
                var head = Rand([Inputs, vocab], 5, 0.3f);
                var bias = Rand([vocab], 6, 0.1f);
                var parameters = new[] { w, head, bias };
                foreach (var t in parameters) t.Gpu();
                void Feed(int step)
                {
                    var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(900 + step);
                    for (int i = 0; i < Batch; i++) labels.SetFlat(i, rng.Next(vocab));
                    labels.MarkModified();
                }
                Feed(0);
                if (residentLabels) labels.Gpu();
                ICompiledTrainingPlan<float> plan;
                using (var scope = GraphMode.EnableTraining(parameters))
                {
                    var h = gpu.TensorTanh(gpu.TensorMatMul(x, w));
                    gpu.FusedLinearCrossEntropyWithLogits(h, head, bias, labels);
                    plan = scope.CompileTraining(parameters);
                }
                using (plan)
                {
                    var concrete = (CompiledTrainingPlan<float>)plan;
                    if (!capture) concrete.DisableGraphStep();
                    plan.ConfigureOptimizer(OptimizerType.AdamW, learningRate: 1e-2f, weightDecay: 0.1f);
                    if (clip > 0) concrete.SetMaxGradNorm(clip);
                    var losses = new double[Steps];
                    for (int s = 0; s < Steps; s++)
                    {
                        if (s > 0) Feed(s);
                        losses[s] = plan.Step().ToArray()[0];
                    }
                    if (capture) AssertGraphCaptured(concrete);
                    bool updateCaptured = TestRequire.NotNull(typeof(CompiledTrainingPlan<float>)
                        .GetField("_capturedOptimizer", BindingFlags.NonPublic | BindingFlags.Instance), "the _capturedOptimizer field").GetValue(concrete) is not null;
                    return (losses, parameters.Select(p => p.ToArray()).ToArray(), updateCaptured, concrete.OptimizerStep);
                }
            }

            var eager = Run(capture: false);
            var captured = Run(capture: true);
            double worst = 0;
            for (int p = 0; p < eager.Weights.Length; p++)
                for (int i = 0; i < eager.Weights[p].Length; i++)
                    worst = Math.Max(worst, Math.Abs(eager.Weights[p][i] - captured.Weights[p][i]));
            _output.WriteLine($"update captured {captured.UpdateCaptured}, optimizer steps {captured.OptimizerStep}/{eager.OptimizerStep}, "
                + $"max |w_captured - w_eager| {worst:G3}, losses eager {string.Join(" ", eager.Losses.Select(l => l.ToString("G6")))}");
            Assert.True(captured.UpdateCaptured, "the fused cross-entropy step's update was not captured into the graph");
            Assert.Equal(Steps, captured.OptimizerStep);
            Assert.Equal(eager.OptimizerStep, captured.OptimizerStep);
            // The labels are redrawn every step, so the loss need not fall; the update must still move the weights.
            Assert.True(eager.Weights[0].Zip(Rand([Inputs, Inputs], 4, 0.3f).ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-2,
                "the eager reference did not move the weights");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            Assert.True(worst <= 1e-5, $"captured weights differ from eager by {worst}");
        }
    }

    private static (double[] Losses, float[][] Weights, bool Replayed) TrainFusedCrossEntropy(IEngine engine, bool capture,
        int badLabelAtStep, bool residentLabels = false)
    {
        const int vocab = 24;
        var labels = new Tensor<int>([Batch]);
        var x = Rand([Batch, Inputs], 1, 1f);
        var w = Rand([Inputs, Inputs], 4, 0.3f);
        var head = Rand([Inputs, vocab], 5, 0.3f);
        var bias = Rand([vocab], 6, 0.1f);
        var parameters = new[] { w, head, bias };
        if (engine is DirectGpuTensorEngine) foreach (var p in parameters) p.Gpu();

        void Feed(int step)
        {
            var rng = new Random(900 + step);
            for (int i = 0; i < Batch; i++) labels.SetFlat(i, step == badLabelAtStep && i == 0 ? vocab : rng.Next(vocab));
            labels.MarkModified();
        }

        ICompiledTrainingPlan<float> plan;
        Feed(0);
        if (residentLabels && engine is DirectGpuTensorEngine) labels.Gpu();
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var h = engine.TensorTanh(engine.TensorMatMul(x, w));
            engine.FusedLinearCrossEntropyWithLogits(h, head, bias, labels);
            plan = scope.CompileTraining(parameters);
        }
        using (plan)
        {
            if (!capture && plan is CompiledTrainingPlan<float> concrete) concrete.DisableGraphStep();
            plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
            var losses = new double[Steps];
            for (int s = 0; s < Steps; s++)
            {
                if (capture && s == badLabelAtStep) AssertGraphCaptured((CompiledTrainingPlan<float>)plan);
                if (s > 0) Feed(s);
                losses[s] = plan.Step().ToArray()[0];
            }
            bool replayed = false;
            if (plan is CompiledTrainingPlan<float> c)
            {
                var execField = typeof(CompiledTrainingPlan<float>)
                    .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)
                    ?? throw new InvalidOperationException("_stepGraphExec field not found.");
                replayed = execField.GetValue(c) is IntPtr handle && handle != IntPtr.Zero;
            }
            return (losses, parameters.Select(p => p.ToArray()).ToArray(), replayed);
        }
    }

    /// <summary>
    /// Ids the step computes on the device (an argmax over a fed input) are read as they are: the resident int refresh
    /// that brings a host write into a device-resident ids buffer must never upload stale host bytes over device-written
    /// ids.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Device_computed_ids_train_like_the_cpu_plan(bool capture)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(capture && Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            var run = TrainDeviceComputedIds(gpu, capture);
            var prior = AiDotNetEngine.Current;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            var truth = TrainDeviceComputedIds(cpu, capture: false);
            AiDotNetEngine.Current = prior;
            _output.WriteLine("cpu " + string.Join(" ", truth.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("gpu " + string.Join(" ", run.Losses.Select(l => l.ToString("G6"))));
            Assert.True(truth.Losses.Distinct().Count() == Steps, "the losses repeat; the comparison would be vacuous");
            if (capture) Assert.True(run.Replayed, "the captured plan is not replaying a graph after warm-up");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(truth.Losses[s] - run.Losses[s]) <= 1e-4 * Math.Max(1, Math.Abs(truth.Losses[s])),
                    $"step {s}: GPU plan loss {run.Losses[s]:G6} != CPU plan {truth.Losses[s]:G6}");
            for (int p = 0; p < truth.Weights.Length; p++)
                for (int i = 0; i < truth.Weights[p].Length; i++)
                    Assert.True(Math.Abs(truth.Weights[p][i] - run.Weights[p][i]) <= 1e-4f,
                        $"param {p}[{i}]: GPU {run.Weights[p][i]} != CPU {truth.Weights[p][i]}");
        }
    }

    private static (double[] Losses, float[][] Weights, bool Replayed) TrainDeviceComputedIds(IEngine engine, bool capture)
    {
        const int rows = 40;
        var scores = Rand([Batch, rows], 11, 1f);
        var x = Rand([Batch, Inputs], 1, 1f);
        var y = Rand([Batch, Outputs], 2, 1f);
        var table = Rand([rows, Inputs], 5, 0.5f);
        var w = Rand([Inputs, Outputs], 4, 0.3f);
        var parameters = new[] { table, w };
        if (engine is DirectGpuTensorEngine) foreach (var p in parameters) p.Gpu();

        void Feed(int step)
        {
            var rng = new Random(800 + step);
            var span = scores.AsWritableSpan();
            for (int i = 0; i < span.Length; i++) span[i] = (float)rng.NextDouble();
            scores.IncrementVersion();
            FeedTarget(y, step);
        }

        ICompiledTrainingPlan<float> plan;
        Feed(0);
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var ids = engine.TensorArgMax(scores, 1);   // computed on the device each step
            var a = engine.TensorIndexSelect(table, ids, 0);
            engine.TensorMSELoss(engine.TensorMatMul(engine.TensorMultiply(a, x), w), y);
            plan = scope.CompileTraining(parameters);
        }
        using (plan)
        {
            if (!capture && plan is CompiledTrainingPlan<float> concrete) concrete.DisableGraphStep();
            plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
            var losses = new double[Steps];
            for (int s = 0; s < Steps; s++)
            {
                if (s > 0) Feed(s);
                losses[s] = plan.Step().ToArray()[0];
            }
            bool replayed = false;
            if (plan is CompiledTrainingPlan<float> c)
            {
                var execField = typeof(CompiledTrainingPlan<float>)
                    .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)
                    ?? throw new InvalidOperationException("_stepGraphExec field not found.");
                replayed = execField.GetValue(c) is IntPtr handle && handle != IntPtr.Zero;
            }
            return (losses, parameters.Select(p => p.ToArray()).ToArray(), replayed);
        }
    }

    /// <summary>
    /// A captured graph reads a device-resident ids tensor through the buffer it baked: if the tensor is given another
    /// buffer (without its version moving), the plan retires the graph and computes the step from the new binding.
    /// </summary>
    [SkippableFact]
    public void A_replay_recovers_when_resident_ids_move_to_another_buffer()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            const int rows = 40;
            var ids = new Tensor<int>([Batch]);
            for (int i = 0; i < Batch; i++) ids.AsWritableSpan()[i] = (5 * i + 1) % rows;
            ids.IncrementVersion();
            ids.Gpu();
            var x = Rand([Batch, Inputs], 1, 1f);
            var y = Rand([Batch, Outputs], 2, 1f);
            var table = Rand([rows, Inputs], 5, 0.5f);
            var w = Rand([Inputs, Outputs], 4, 0.3f);
            var parameters = new[] { table, w };
            foreach (var p in parameters) p.Gpu();
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var a = gpu.TensorIndexSelect(table, ids, 0);
                gpu.TensorMSELoss(gpu.TensorMatMul(gpu.TensorMultiply(a, x), w), y);
                plan = scope.CompileTraining(parameters);
            }
            using (plan)
            {
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                for (int s = 0; s < Steps; s++) plan.Step();
                var execField = typeof(CompiledTrainingPlan<float>)
                    .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)
                    ?? throw new InvalidOperationException("_stepGraphExec field not found.");
                Assert.True(execField.GetValue(plan) is IntPtr handle && handle != IntPtr.Zero,
                    "the captured plan is not replaying a graph after warm-up");
                // A replacement buffer with a different lookup, at the same version.
                var backend = gpu.GetBackend()!;
                var replacement = ids.ToArray().Select(id => (id + 1) % rows).ToArray();
                var cpu = new CpuEngine();
                var hostTable = new Tensor<float>(table.ToArray(), table.Shape.ToArray());
                var hostWeight = new Tensor<float>(w.ToArray(), w.Shape.ToArray());
                var selected = cpu.TensorIndexSelect(hostTable, new Tensor<int>(replacement, new[] { Batch }), 0);
                var expected = cpu.TensorMSELoss(cpu.TensorMatMul(cpu.TensorMultiply(selected, x), hostWeight), y).ToArray()[0];
                var moved = backend.AllocateBuffer(AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngine.ToFloatArray(replacement));
                var original = ids._gpuBuffer;
                int version = ids._gpuBufferVersion;
                ids._gpuBuffer = moved;
                ids._gpuBufferVersion = version;
                try
                {
                    var loss = plan.Step().ToArray();
                    Assert.Single(loss);
                    Assert.InRange(Math.Abs(loss[0] - expected), 0f, 1e-4f * (1f + Math.Abs(expected)));
                    Assert.Equal(IntPtr.Zero, (IntPtr)execField.GetValue(plan)!);
                }
                finally
                {
                    ids._gpuBuffer = original;
                    ids._gpuBufferVersion = version;
                    moved.Dispose();
                }
            }
        }
    }

    private static (double[] Losses, float[][] Weights, bool Replayed, long Replays, long CaptureHostTransfers) TrainHostIdSelects(IEngine engine, bool capture,
        bool residentIds = false, bool viewIds = false)
    {
        const int rows = 40;
        var fedBase = new Tensor<int>([Batch + 3]);
        var fed = viewIds ? fedBase.Slice(0, 2, 2 + Batch) : new Tensor<int>([Batch]);
        var constant = new Tensor<int>([Batch]);
        for (int i = 0; i < Batch; i++) constant.AsWritableSpan()[i] = (7 * i + 3) % rows;
        var x = Rand([Batch, Inputs], 1, 1f);
        var y = Rand([Batch, Outputs], 2, 1f);
        var tableA = Rand([rows, Inputs], 5, 0.5f);
        var tableB = Rand([rows, Inputs], 6, 0.5f);
        var w = Rand([Inputs, Outputs], 4, 0.3f);
        var parameters = new[] { tableA, tableB, w };
        if (engine is DirectGpuTensorEngine) foreach (var p in parameters) p.Gpu();

        void Feed(int step)
        {
            var rng = new Random(700 + step);
            var written = viewIds ? fedBase : fed;
            var span = written.AsWritableSpan();
            int offset = viewIds ? 2 : 0;
            for (int i = 0; i < span.Length; i++) span[i] = 0;
            for (int i = 0; i < Batch; i++) span[offset + i] = rng.Next(rows);
            written.IncrementVersion();
            FeedTarget(y, step);
        }

        ICompiledTrainingPlan<float> plan;
        Feed(0);
        if (residentIds && engine is DirectGpuTensorEngine) (viewIds ? fedBase : fed).Gpu();
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var a = engine.TensorIndexSelect(tableA, fed, 0);
            var b = engine.TensorIndexSelect(tableB, constant, 0);
            var h = engine.TensorAdd(engine.TensorMultiply(a, x), engine.TensorMultiplyScalar(b, 0.5f));
            engine.TensorMSELoss(engine.TensorMatMul(h, w), y);
            plan = scope.CompileTraining(parameters);
        }
        using (plan)
        {
            if (!capture && plan is CompiledTrainingPlan<float> concrete) concrete.DisableGraphStep();
            plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
            var losses = new double[Steps];
            long transfersBefore = CaptureHostTransfers(engine);
            int recordedAtStep3 = -1;
            for (int s = 0; s < Steps; s++)
            {
                if (s > 0) Feed(s);
                losses[s] = plan.Step().ToArray()[0];
                if (engine is DirectGpuTensorEngine g && s == 3) recordedAtStep3 = g.CapturedResidentIndexCount;
            }
            // One record per tensor: the pre-replay refresh list does not grow with the steps.
            if (engine is DirectGpuTensorEngine ge && recordedAtStep3 >= 0)
                Assert.Equal(recordedAtStep3, ge.CapturedResidentIndexCount);
            bool replayed = false;
            if (plan is CompiledTrainingPlan<float> c)
            {
                var execField = typeof(CompiledTrainingPlan<float>)
                    .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)
                    ?? throw new InvalidOperationException("_stepGraphExec field not found.");
                replayed = execField.GetValue(c) is IntPtr handle && handle != IntPtr.Zero;
            }
            long replays = plan is CompiledTrainingPlan<float> counted ? counted.PlanGraphReplayCountForTests : 0;
            return (losses, parameters.Select(p => p.ToArray()).ToArray(), replayed, replays,
                CaptureHostTransfers(engine) - transfersBefore);
        }
    }

    /// <summary>
    /// A replay copies only the inputs the host changed since the replay that last copied them (the step I/O prologue's
    /// copy mask): fed every third step, once, or one input every step and the other once, a captured plan must train
    /// exactly like the eager one, through the replays that skip every copy, make every copy, or make exactly one. With
    /// the data device-resident the skip is decided on the storage version alone, and must train the same.
    /// </summary>
    [SkippableTheory]
    [InlineData(3, 3, false)]
    [InlineData(1000, 1000, false)]
    [InlineData(1, 1000, false)]
    [InlineData(1000, 1, false)]
    [InlineData(3, 3, true)]
    [InlineData(1000, 1000, true)]
    [InlineData(1, 1000, true)]
    public void A_replay_copies_only_the_inputs_that_changed(int feedEvery, int feedTargetEvery, bool resident)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false, feedEvery: feedEvery, feedTargetEvery: feedTargetEvery,
                residentInputs: resident);
            // Every clear-bit input's replay staging is poisoned after the mask is submitted: only a skipped copy keeps it out.
            var captured = Train(gpu, capture: true, feedEvery: feedEvery, feedTargetEvery: feedTargetEvery,
                poisonSkippedStaging: true, residentInputs: resident);
            _output.WriteLine("eager    " + string.Join(" ", eager.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("captured " + string.Join(" ", captured.Losses.Select(l => l.ToString("G6"))));
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");
            Assert.True(captured.UpdateCapturedInGraph, "the replayed graph does not run the optimizer update (step I/O)");
            // Fed every third step, two of every three replays skip both inputs; fed once, every replay after the first; fed
            // one input every step and the other once, every replay after the first copies exactly one.
            Assert.True(captured.InputCopiesSkipped > 0, "no replay skipped an unchanged input's copy");
            Assert.True(captured.PoisonedSkippedCopies > 0, "no replay with a clear mask bit had its staging poisoned");
            if (feedEvery != feedTargetEvery)
                Assert.True(captured.MixedMaskReplays > 0, "no replay copied one input and skipped the other");
            if (resident)
                Assert.True(captured.ResidentCopiesSkipped > 0, "no resident input was skipped on its version alone");
            else
                Assert.Equal(0L, captured.ResidentCopiesSkipped);
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// A batch copied into the plan's input on the device (TensorCopy of a device-resident tensor, as a GAN feeds its
    /// discriminator the [real; fake] batch it concatenates on the GPU) is already in the graph's buffer: the replay must
    /// not lease the input's host array, which downloaded the batch only to stage it straight back, and must stage the
    /// next host-written batch again. Alternating the two feeds, a captured plan must train exactly like the eager one.
    /// </summary>
    [SkippableFact]
    public void A_device_copied_batch_replays_without_a_host_round_trip()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false, deviceFeedOddSteps: true);
            var captured = Train(gpu, capture: true, deviceFeedOddSteps: true, poisonSkippedStaging: true);
            _output.WriteLine("eager    " + string.Join(" ", eager.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("captured " + string.Join(" ", captured.Losses.Select(l => l.ToString("G6"))));
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");
            Assert.True(captured.DeviceWrittenSkipped > 0, "no replay used a device-copied batch in place");
            Assert.True(captured.PoisonedSkippedCopies > 0, "no replay with a clear mask bit had its staging poisoned");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// Every replay reseeds the loss gradient (the step I/O prologue copies the seed in place of a copy node): with its
    /// device buffer zeroed between replays, a captured step must still train exactly like the eager step. Without the
    /// reseed the backward would start from zero and the weights would stop moving.
    /// </summary>
    [SkippableTheory]
    [InlineData(OptimizerType.Adam)]
    [InlineData(OptimizerType.SGD)]
    public void Every_replay_reseeds_the_loss_gradient(OptimizerType optimizer)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false, optimizer: optimizer);
            var captured = Train(gpu, capture: true, optimizer: optimizer, clobberLossGradient: true);
            _output.WriteLine("eager    " + string.Join(" ", eager.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("captured " + string.Join(" ", captured.Losses.Select(l => l.ToString("G6"))));
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");
            Assert.True(captured.UpdateCapturedInGraph, "the replayed graph does not run the optimizer update (step I/O)");
            Assert.True(captured.ClobberedLossGradient, "the loss gradient had no device buffer to zero");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// A non-finite gradient on a replayed step must discard that step entirely - no moment or weight written - and
    /// report it, exactly as an eager step does. On CUDA the decision is made on the device (the multi-tensor Adam
    /// kernel reads the gradients' sum of squares) and the host learns of it from an asynchronous readback, so the
    /// skip report and the step counter must still come out as if the host had checked before launching.
    /// <para>With gradient clipping on, the guard reuses the clip's sum of squares of the same gradients; clipping
    /// switched off at the non-finite step must not let the previous step's (finite) clip sum stand in for it.</para>
    /// </summary>
    [SkippableTheory]
    [InlineData(0.0, int.MaxValue)]
    [InlineData(0.5, int.MaxValue)]
    [InlineData(0.5, 6)]
    public void A_non_finite_gradient_discards_the_replayed_step_like_the_eager_step(double maxGradNorm, int clipOffFromStep)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            const int nonFiniteStep = 6;   // after warm-up and capture: a replay
            var eager = Train(gpu, capture: false, nonFiniteStep: nonFiniteStep, maxGradNorm: maxGradNorm, clipOffFromStep: clipOffFromStep);
            var captured = Train(gpu, capture: true, nonFiniteStep: nonFiniteStep, maxGradNorm: maxGradNorm, clipOffFromStep: clipOffFromStep);
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");
            // Clipped or not: the clip is captured with the update, so the graph's own update makes the discard.
            Assert.True(captured.UpdateCapturedInGraph, "the discard was not made by the graph's own update (step I/O)");

            foreach (var (name, run) in new[] { ("eager", eager), ("captured", captured) })
            {
                Assert.True(run.SkipReportedAtNonFiniteStep, $"{name}: the non-finite step was not reported as skipped");
                Assert.False(run.SkipReportedAfterNonFiniteStep, $"{name}: the finite step after it was reported as skipped");
                Assert.Equal(1, run.NonFiniteStepsSkipped);
                Assert.Equal(Steps - 1, run.OptimizerStep);
                for (int p = 0; p < run.WeightsBeforeNonFiniteStep.Length; p++)
                    Assert.Equal(run.WeightsBeforeNonFiniteStep[p], run.WeightsAfterNonFiniteStep[p]);
            }
            for (int s = 0; s < Steps; s++)
            {
                if (s == nonFiniteStep) continue;
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            }
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// The optimizer update inside the step graph reads each step's learning rate (and Adam's step number) from the
    /// device, picked by the device's own count of applied steps out of a table the host writes ahead. A schedule that
    /// changes the rate every step, and a non-finite step that must not advance the count, are where a stale or
    /// off-by-one choice would show: the replayed plan must train exactly like the eager plan.
    /// </summary>
    [SkippableTheory]
    [InlineData(OptimizerType.Adam, -1)]
    [InlineData(OptimizerType.Adam, 6)]
    [InlineData(OptimizerType.AdamW, 7)]
    [InlineData(OptimizerType.SGD, 6)]
    public void A_scheduled_update_inside_the_graph_trains_like_the_eager_step(OptimizerType optimizer, int nonFiniteStep)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var schedule = LrSchedule.Cosine(optimizer == OptimizerType.SGD ? 0.1 : 2e-2, Steps, 1e-3);
            var eager = Train(gpu, capture: false, schedule: schedule, optimizer: optimizer, nonFiniteStep: nonFiniteStep);
            var captured = Train(gpu, capture: true, schedule: schedule, optimizer: optimizer, nonFiniteStep: nonFiniteStep);
            _output.WriteLine("eager    " + string.Join(" ", eager.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("captured " + string.Join(" ", captured.Losses.Select(l => l.ToString("G6"))));
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");
            Assert.True(captured.UpdateCapturedInGraph, "the replayed graph does not run the optimizer update (step I/O)");
            Assert.Equal(eager.OptimizerStep, captured.OptimizerStep);
            Assert.Equal(eager.CheckpointStep, captured.CheckpointStep);
            Assert.Equal(eager.NonFiniteStepsSkipped, captured.NonFiniteStepsSkipped);
            for (int s = 0; s < Steps; s++)
            {
                if (s == nonFiniteStep) continue;
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            }
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    private static AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy? CapturedClipPolicy(CompiledTrainingPlan<float> plan)
    {
        var captured = typeof(CompiledTrainingPlan<float>)
            .GetField("_capturedOptimizer", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(plan);
        return captured is null ? null
            : (AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy)captured.GetType().GetProperty("ClipPolicy")!.GetValue(captured)!;
    }

    /// <summary>
    /// A clipped plan keeps its optimizer update in the step graph: the global-norm clip (norm, coefficient and scale,
    /// all device kernels) is captured ahead of it, as PyTorch's foreach clip_grad_norm_ runs inside a captured step.
    /// Refusing to capture it put every clipped model on the eager update after each replay, whose finiteness read
    /// held the host to one step ahead of the device. The replayed steps must clip and train exactly like the eager
    /// ones. The clip scales the gradients in place, so the last step's gradients show it directly: their norm is above
    /// 0.05 unclipped and at most 0.05 clipped (Adam's loss alone would not show it, being nearly invariant to a
    /// uniform gradient scale).
    /// </summary>
    [SkippableTheory]
    [InlineData(OptimizerType.Adam, AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.LeaveUnscaled)]
    [InlineData(OptimizerType.Adam, AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.Propagate)]
    [InlineData(OptimizerType.AdamW, AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.ZeroNonFinite)]
    [InlineData(OptimizerType.SGD, AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.LeaveUnscaled)]
    public void A_clipped_step_captures_its_clip_with_the_update_and_trains_like_the_eager_step(OptimizerType optimizer,
        AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy policy)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var unclipped = Train(gpu, capture: false, optimizer: optimizer);
            var eager = Train(gpu, capture: false, optimizer: optimizer, maxGradNorm: 0.05, clipPolicy: policy);
            var captured = Train(gpu, capture: true, optimizer: optimizer, maxGradNorm: 0.05, clipPolicy: policy);
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");
            Assert.True(captured.UpdateCapturedInGraph, "a clipped plan's update was left out of the step graph");
            Assert.Equal(0.05, captured.CapturedClipNorm);
            Assert.Equal(policy, captured.CapturedClipPolicy);
            static double Norm(float[][] gradients) =>
                Math.Sqrt(gradients.Sum(g => g.Sum(v => (double)v * v)));
            Assert.True(Norm(unclipped.LastGradients) > 0.05 * 1.5,
                $"this model's gradient norm {Norm(unclipped.LastGradients):G4} is too small for a 0.05 clip to show");
            Assert.True(Norm(captured.LastGradients) <= 0.05 * (1 + 1e-4),
                $"the replayed step's gradients were not clipped: norm {Norm(captured.LastGradients):G6}");
            for (int p = 0; p < eager.LastGradients.Length; p++)
                for (int i = 0; i < eager.LastGradients[p].Length; i++)
                    Assert.True(Math.Abs(eager.LastGradients[p][i] - captured.LastGradients[p][i]) <= 1e-6f,
                        $"grad {p}[{i}]: captured {captured.LastGradients[p][i]} != eager {eager.LastGradients[p][i]}");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// A clip of each gradient on its own runs inside the step graph with the update, from the start or switched on after
    /// a graph without it was captured, and trains like the uncaptured step.
    /// </summary>
    [SkippableTheory]
    [InlineData(OptimizerType.Adam, GradientClipKind.NormPerTensor, 0.02, 0, 0)]
    [InlineData(OptimizerType.AdamW, GradientClipKind.Value, 0.002, 0, 0)]
    [InlineData(OptimizerType.SGD, GradientClipKind.NormPerTensor, 0.02, 0, 0)]
    [InlineData(OptimizerType.SGD, GradientClipKind.Value, 0.002, 0, 0)]
    [InlineData(OptimizerType.Adam, GradientClipKind.NormPerTensor, 0.02, 0.05, 0)]
    [InlineData(OptimizerType.Adam, GradientClipKind.NormPerTensor, 0.02, 0, 6)]
    [InlineData(OptimizerType.SGD, GradientClipKind.Value, 0.002, 0, 6)]
    [InlineData(OptimizerType.Adam, GradientClipKind.NormPerTensor, 1e6, 0, 0)]
    public void A_clip_of_each_gradient_is_captured_with_the_update_and_trains_like_the_eager_step(OptimizerType optimizer,
        GradientClipKind kind, double limit, double globalNorm, int fromStep)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false, optimizer: optimizer, maxGradNorm: globalNorm, eachClip: kind, eachClipLimit: limit, eachClipFromStep: fromStep);
            var captured = Train(gpu, capture: true, optimizer: optimizer, maxGradNorm: globalNorm, eachClip: kind, eachClipLimit: limit, eachClipFromStep: fromStep);
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");
            Assert.True(captured.UpdateCapturedInGraph, "a clipped plan's update was left out of the step graph");
            Assert.Equal(kind, captured.CapturedEachClip);
            double Size(float[] g) => kind == GradientClipKind.Value ? g.Max(v => Math.Abs((double)v)) : Math.Sqrt(g.Sum(v => (double)v * v));
            Assert.All(captured.LastGradients, g => Assert.True(Size(g) <= limit * (1 + 1e-5), $"a gradient was not clipped: {Size(g):G6}"));
            if (limit < 1)
                Assert.True(Train(gpu, capture: false, optimizer: optimizer).LastGradients.Any(g => Size(g) > limit * 1.5),
                    "this model's gradients are too small for the clip to show");
            for (int p = 0; p < eager.LastGradients.Length; p++)
                for (int i = 0; i < eager.LastGradients[p].Length; i++)
                    Assert.True(Math.Abs(eager.LastGradients[p][i] - captured.LastGradients[p][i]) <= 1e-6f,
                        $"grad {p}[{i}]: captured {captured.LastGradients[p][i]} != eager {eager.LastGradients[p][i]}");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// The Error policy raises from a host read of the norm record, which a captured step cannot make: that plan keeps
    /// the eager update. A policy switched after capture retires the graph that baked the old one, and the next capture
    /// applies the new one.
    /// </summary>
    [SkippableFact]
    public void The_clip_policy_decides_and_retires_the_captured_update()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var error = Train(gpu, capture: true, maxGradNorm: 0.05, clipPolicy: AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.Error);
            Assert.False(error.UpdateCapturedInGraph, "the Error policy's update was captured: it needs a host read");

            var eager = Train(gpu, capture: false, maxGradNorm: 0.05, policyFromStep: 6, policyThen: AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.ZeroNonFinite);
            var switched = Train(gpu, capture: true, maxGradNorm: 0.05, policyFromStep: 6, policyThen: AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.ZeroNonFinite);
            Assert.Equal(AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.LeaveUnscaled, switched.ClipPolicyBeforeSwitch);
            Assert.Equal(AiDotNet.Tensors.Engines.Gpu.NonFiniteGradientPolicy.ZeroNonFinite, switched.CapturedClipPolicy);
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - switched.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {switched.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
        }
    }

    /// <summary>
    /// Gradient clipping switched on after the update was captured into the graph: that graph's update knows nothing of
    /// clipping, so the plan must retire it, and the graph it captures next clips (on the device, inside the step) as
    /// the eager step does.
    /// </summary>
    [SkippableFact]
    public void Clipping_switched_on_after_capture_is_applied_like_the_eager_step()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false, clipOnFromStep: 6);
            var captured = Train(gpu, capture: true, clipOnFromStep: 6);
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");
            Assert.True(captured.UpdateCapturedBeforeClip, "the update was not captured into the graph before clipping was switched on");
            Assert.True(captured.UpdateCapturedInGraph, "the update was not captured again after clipping was switched on");
            Assert.Equal(0.5, captured.CapturedClipNorm);   // not the unclipped graph from before the switch
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// A capture that fails (any capture-unsafe op) falls back to the eager step. It must then train exactly like a
    /// plan that never tried: the pre-pass it ran bound the gradient accumulators to device buffers, and leaving them
    /// bound made the eager step's in-place gradient adds land on never-zeroed device memory.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void A_failed_capture_trains_exactly_like_the_eager_step(bool failInsideCapture, bool composedMse)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            // failInsideCapture: the capture aborts from INSIDE, after its forward and backward already issued and
            // allocated there (a host read of a resident value - how a TabDDPM fused step failed). Buffers the aborted
            // capture handed out were graph-owned addresses, and the eager fallback then faulted on them (CUDA 700).
            var eager = Train(gpu, capture: false, composedMse: composedMse);
            var failed = Train(gpu, capture: true, failCapture: !failInsideCapture, composedMse: composedMse,
                failInsideCapture: failInsideCapture);
            _output.WriteLine("eager  " + string.Join(" ", eager.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("failed " + string.Join(" ", failed.Losses.Select(l => l.ToString("G6"))));
            for (int s = 0; s < Steps; s++) _output.WriteLine($"failed step {s}: {failed.StepStates[s]}");

            Assert.False(failed.ReplayedAGraph, "the forced capture failure did not take effect");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - failed.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: loss after a failed capture {failed.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - failed.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: after a failed capture {failed.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// Retiring a graph that RAN (ConfigureOptimizer, frozen-weight specialization, Dispose, the host optimizer path)
    /// must keep that step's results. The rollback used to discard every pending device-to-host download - right for
    /// a failed capture's pre-pass, wrong here, where the device holds the only copy of the loss and gradients.
    /// </summary>
    [SkippableFact]
    public void Retiring_a_replayed_graph_keeps_the_last_steps_loss_and_gradients()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false);
            var retired = Train(gpu, capture: true, retireGraphBeforeLastRead: true);
            int last = Steps - 1;
            Assert.True(Math.Abs(eager.Losses[last] - retired.Losses[last]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[last])),
                $"last loss after retiring the graph {retired.Losses[last]:G6} != eager {eager.Losses[last]:G6}");
            for (int p = 0; p < eager.LastGradients.Length; p++)
                for (int i = 0; i < eager.LastGradients[p].Length; i++)
                    Assert.True(Math.Abs(eager.LastGradients[p][i] - retired.LastGradients[p][i]) <= 1e-5f,
                        $"grad {p}[{i}] after retiring the graph {retired.LastGradients[p][i]} != eager {eager.LastGradients[p][i]}");
        }
    }

    /// <summary>
    /// Retiring a replayed graph lands the step's RESULTS on the host, not its forward intermediates: an intermediate
    /// can hold a pending download from a device buffer the pool has already taken back, and materializing it threw
    /// ObjectDisposedException out of Dispose (AiDotNet's TFT on the GPU, AiDotNet#1804). The results must still land.
    /// </summary>
    [SkippableFact]
    public void Retiring_a_replayed_graph_skips_an_intermediate_whose_buffer_was_released()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false);
            var retired = Train(gpu, capture: true, releasedIntermediateDownload: true);
            Assert.True(retired.ReleasedIntermediatePending, "the released intermediate's download was not pending, so the test proves nothing");
            int last = Steps - 1;
            Assert.True(Math.Abs(eager.Losses[last] - retired.Losses[last]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[last])),
                $"last loss after retiring the graph {retired.Losses[last]:G6} != eager {eager.Losses[last]:G6}");
            for (int p = 0; p < eager.LastGradients.Length; p++)
                for (int i = 0; i < eager.LastGradients[p].Length; i++)
                    Assert.True(Math.Abs(eager.LastGradients[p][i] - retired.LastGradients[p][i]) <= 1e-5f,
                        $"grad {p}[{i}] after retiring the graph {retired.LastGradients[p][i]} != eager {eager.LastGradients[p][i]}");
        }
    }

    /// <summary>
    /// A time-major input sliced per step, each slice reshaped to a row and sliced again (DeepAR's packed batch,
    /// AiDotNet#1804): every op stays resident, so the step must still capture. Before, the reshaped slice was read
    /// as a host constant and uploaded inside the capture, which aborted it and left the plan replaying every op
    /// from the host for the rest of training.
    /// </summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_sliced_and_reshaped_input_does_not_block_capture(bool reshape)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            const int Time = 5, Feat = 1;
            float[] TrainOnce(bool capture)
            {
            var x = Rand([Time, Feat, Batch], 1, 1f);
            var y = Rand([Hidden, Batch], 2, 1f);
            var w = Rand([Hidden, Feat], 3, 0.3f);
            w.Gpu();
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(new[] { w }))
            {
                Tensor<float>? acc = null;
                for (int t = 0; t < Time; t++)
                {
                    var slice = gpu.TensorNarrow(x, 0, t, 1);                         // [1, Feat, Batch]
                    var step = reshape ? gpu.Reshape(slice, new[] { Feat, Batch }) : slice;
                    var row = reshape ? gpu.TensorNarrow(step, 0, 0, 1)              // [1, Batch]
                                      : gpu.Reshape(gpu.TensorNarrow(step, 1, 0, 1), new[] { 1, Batch });
                    var h = gpu.Tanh(gpu.TensorMatMul(w, row));                      // [Hidden, Batch]
                    acc = acc is null ? h : gpu.TensorAdd(acc, h);
                }
                var diff = gpu.TensorSubtract(acc!, y);
                gpu.ReduceMean(gpu.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
                plan = scope.CompileTraining(new[] { w });
            }
            using (plan)
            {
                var concrete = (CompiledTrainingPlan<float>)plan;
                if (!capture) concrete.DisableGraphStep();
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                for (int s = 0; s < Steps; s++) { FeedBatch(x, y, s); plan.Step(); }
                if (capture)
                {
                    Assert.True(concrete.GraphCaptureFailureReason is null,
                        "capture failed: " + concrete.GraphCaptureFailureReason);
                    AssertGraphCaptured(concrete);
                }
            }
            return w.ToArray();
            }
            // The captured replay must train exactly as the eager plan does, slice for slice.
            var eager = TrainOnce(capture: false);
            var captured = TrainOnce(capture: true);
            for (int i = 0; i < eager.Length; i++)
                Assert.True(Math.Abs(eager[i] - captured[i]) <= 1e-5f, $"w[{i}] captured {captured[i]} != eager {eager[i]}");
        }
    }

    /// <summary>
    /// A plan with several float-index embedding gathers - one fed by the caller's ids, one through a constant address
    /// table, one through ids the plan itself computed on the device (an address looked up by an earlier gather, as a
    /// factored embedding does) - must train like the CPU plan, eager and captured. The resident gather kept ONE engine-wide
    /// index buffer: every gather's forward and backward read whichever indices were uploaded last, and indices computed
    /// on the device were read back to the host, which a capture cannot do.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, 7)]
    [InlineData(true, 7)]
    [InlineData(true, 3)]
    [InlineData(true, 5)]
    public void A_plan_with_several_float_index_gathers_trains_like_the_cpu_plan(bool capture, int gathers)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(capture && Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            var run = TrainSeveralGathers(gpu, capture, gathers);
            var prior = AiDotNetEngine.Current;
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            var truth = TrainSeveralGathers(cpu, capture: false, gathers);
            AiDotNetEngine.Current = prior;
            _output.WriteLine("cpu " + string.Join(" ", truth.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("gpu " + string.Join(" ", run.Losses.Select(l => l.ToString("G6"))));
            Assert.True(truth.Losses.Distinct().Count() == Steps, "the losses repeat; the comparison would be vacuous");
            if (capture) Assert.True(run.Replayed, "the captured plan is not replaying a graph after warm-up");
            if (capture)
            {
                // Every step after the capture replays the graph, and the capture made no host transfer (a download or
                // an upload inside it aborts the capture; the host path's read of a device input was such a download).
                Assert.True(run.Replays >= Steps - 4, $"only {run.Replays} graph replays in {Steps} steps");
                Assert.Equal(0, run.CaptureHostTransfers);
            }
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(truth.Losses[s] - run.Losses[s]) <= 1e-4 * Math.Max(1, Math.Abs(truth.Losses[s])),
                    $"step {s}: GPU plan loss {run.Losses[s]:G6} != CPU plan {truth.Losses[s]:G6}");
            for (int p = 0; p < truth.Weights.Length; p++)
                for (int i = 0; i < truth.Weights[p].Length; i++)
                    Assert.True(Math.Abs(truth.Weights[p][i] - run.Weights[p][i]) <= 1e-4f,
                        $"param {p}[{i}]: GPU {run.Weights[p][i]} != CPU {truth.Weights[p][i]}");
        }
    }

    private static (double[] Losses, float[][] Weights, bool Replayed, long Replays, long CaptureHostTransfers) TrainSeveralGathers(IEngine engine, bool capture, int gathers)
    {
        const int vocab = 40, slots = 7;
        var floatIds = new Tensor<float>([Batch]);
        var y = Rand([Batch, Outputs], 2, 1f);
        var tokenTable = Rand([vocab, Inputs], 5, 0.5f);
        var slotTable = Rand([slots, Inputs], 6, 0.5f);
        var rowTable = Rand([vocab, Inputs], 7, 0.5f);
        // A constant (non-trained) address column: token v -> slot (3v + 1) mod slots, stored as floats.
        var address = new Tensor<float>([vocab, 1]);
        for (int v = 0; v < vocab; v++) address.AsWritableSpan()[v] = (3 * v + 1) % slots;
        // A constant id list for the third gather: rows (5i + 2) mod vocab.
        var constIds = new Tensor<float>([Batch]);
        for (int i = 0; i < Batch; i++) constIds.AsWritableSpan()[i] = (5 * i + 2) % vocab;
        var w = Rand([Inputs, Outputs], 4, 0.3f);
        var parameters = new[] { tokenTable, slotTable, rowTable, w };
        if (engine is DirectGpuTensorEngine) foreach (var p in parameters) p.Gpu();

        void Feed(int step)
        {
            var rng = new Random(500 + step);
            var span = floatIds.AsWritableSpan();
            for (int i = 0; i < Batch; i++) span[i] = rng.Next(vocab);
            floatIds.IncrementVersion();
            FeedTarget(y, step);
        }

        ICompiledTrainingPlan<float> plan;
        Feed(0);
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var token = engine.TensorEmbeddingLookupFromFloatIndices(tokenTable, floatIds);                 // caller's ids
            var slotIds = engine.Reshape(engine.TensorEmbeddingLookupFromFloatIndices(address, floatIds), [Batch]);
            var slot = engine.TensorEmbeddingLookupFromFloatIndices(slotTable, slotIds);                    // device ids
            var row = engine.TensorEmbeddingLookupFromFloatIndices(rowTable, constIds);                     // constant ids
            // gathers: 1 = the caller's ids (always), 2 = device-computed ids, 4 = constant ids.
            var x = token;
            if ((gathers & 2) != 0) x = engine.TensorAdd(x, engine.TensorMultiplyScalar(slot, 2f));
            if ((gathers & 4) != 0) x = engine.TensorAdd(x, engine.TensorMultiplyScalar(row, -0.5f));
            engine.TensorMSELoss(engine.TensorMatMul(x, w), y);
            plan = scope.CompileTraining(parameters);
        }
        using (plan)
        {
            if (!capture && plan is CompiledTrainingPlan<float> concrete) concrete.DisableGraphStep();
            plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
            var losses = new double[Steps];
            long transfersBefore = CaptureHostTransfers(engine);
            for (int s = 0; s < Steps; s++)
            {
                if (s > 0) Feed(s);
                losses[s] = plan.Step().ToArray()[0];
            }
            bool replayed = false;
            if (plan is CompiledTrainingPlan<float> c)
            {
                var execField = typeof(CompiledTrainingPlan<float>)
                    .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)
                    ?? throw new InvalidOperationException("_stepGraphExec field not found.");
                replayed = execField.GetValue(c) is IntPtr handle && handle != IntPtr.Zero;
            }
            long replays = plan is CompiledTrainingPlan<float> counted ? counted.PlanGraphReplayCountForTests : 0;
            return (losses, parameters.Select(p => p.ToArray()).ToArray(), replayed, replays,
                CaptureHostTransfers(engine) - transfersBefore);
        }
    }

    /// <summary>
    /// Host transfers made inside a stream capture so far: the engine's CUDA backend entry points, plus every raw driver
    /// transfer or synchronous allocation this thread issued while capturing (cuDNN workspaces, cuBLAS memory, the binding
    /// wrappers), which no backend counter sees.
    /// </summary>
    private static long CaptureHostTransfers(IEngine engine) =>
        (engine is DirectGpuTensorEngine g && g.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend cuda
            ? cuda.HostTransfersDuringCapture : 0)
        + AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.RawHostTransfersDuringCaptureOnThisThread;

    /// <summary>
    /// A null <see cref="CompiledTrainingPlan{T}.GraphCaptureFailureReason"/> also means capture was never tried (an
    /// ineligible step, a disabled graph), and then a "captured" run compares eager with eager. Require the graph.
    /// </summary>
    private static void AssertGraphCaptured(CompiledTrainingPlan<float> plan)
    {
        var exec = (IntPtr)typeof(CompiledTrainingPlan<float>)
            .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(plan)!;
        Assert.True(exec != IntPtr.Zero, "no graph was captured, so the captured run compared eager with eager");
    }

    private static bool TryCudaCapture(DirectGpuTensorEngine? gpu)
    {
        if (gpu is null) return false;
        if (gpu.GetBackend() is not AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend) return false;
        return Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") != "0";
    }

    /// <summary>
    /// Compiles a one-layer step around <paramref name="body"/>, trains it eagerly and captured, and requires the
    /// capture to succeed and both to end on the same weights. Returns the captured plan's failure reason (null).
    /// </summary>
    private static void AssertCapturesLikeEager(DirectGpuTensorEngine gpu, int[] xShape, int[] yShape, int[] wShape,
        Func<Tensor<float>, Tensor<float>, Tensor<float>, Tensor<float>> body)
    {
        float[] TrainOnce(bool capture)
        {
            var x = Rand(xShape, 11, 1f);
            var y = Rand(yShape, 12, 1f);
            var w = Rand(wShape, 13, 0.3f);
            w.Gpu();
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(new[] { w }))
            {
                var diff = gpu.TensorSubtract(body(x, y, w), y);
                gpu.ReduceMean(gpu.TensorMultiply(diff, diff), Enumerable.Range(0, yShape.Length).ToArray(), keepDims: false);
                plan = scope.CompileTraining(new[] { w });
            }
            using (plan)
            {
                var concrete = (CompiledTrainingPlan<float>)plan;
                if (!capture) concrete.DisableGraphStep();
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                for (int s = 0; s < Steps; s++) { FeedBatch(x, y, s); plan.Step(); }
                if (capture)
                {
                    Assert.True(concrete.GraphCaptureFailureReason is null, "capture failed: " + concrete.GraphCaptureFailureReason);
                    AssertGraphCaptured(concrete);
                }
            }
            return w.ToArray();
        }
        var eager = TrainOnce(capture: false);
        var captured = TrainOnce(capture: true);
        for (int i = 0; i < eager.Length; i++)
            Assert.True(Math.Abs(eager[i] - captured[i]) <= 1e-5f * Math.Max(1f, Math.Abs(eager[i])),
                $"w[{i}] captured {captured[i]} != eager {eager[i]}");
    }

    /// <summary>
    /// A max reduction in the step (a stabilized softmax: exp(h - max h)) under compiled GPU training. The GPU
    /// ReduceMax recorded through its index-returning variant, which is not graph-capturable and threw, so the WHOLE
    /// step was rejected and the model trained on the eager tape with a host optimizer (AiDotNet#1804: Autoformer,
    /// 5.5x slower than PyTorch). It must now compile, capture, and train exactly as the eager plan does.
    /// </summary>
    [SkippableFact]
    public void A_max_reduction_compiles_and_captures()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(TryCudaCapture(gpu), "Whole-step graph capture is CUDA-only or disabled.");
            AssertCapturesLikeEager(gpu, [Inputs, Batch], [Hidden, Batch], [Hidden, Inputs], (x, y, w) =>
            {
                var h = gpu.Tanh(gpu.TensorMatMul(w, x));                                  // [Hidden, Batch]
                var shifted = gpu.TensorSubtract(h, gpu.ReduceMax(h, new[] { 0 }, keepDims: true));
                return gpu.TensorExp(shifted);
            });
        }
    }

    /// <summary>
    /// A broadcast in which both operands expand ([B, C, 1] + [1, C, C], Autoformer's lag ranking). The GPU's general
    /// broadcast declined under capture and the CPU base downloaded an operand, aborting the capture for the whole
    /// step (AiDotNet#1804). It must now capture and train exactly as the eager plan does.
    /// </summary>
    [SkippableFact]
    public void A_two_sided_broadcast_captures()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(TryCudaCapture(gpu), "Whole-step graph capture is CUDA-only or disabled.");
            const int C = 6;
            AssertCapturesLikeEager(gpu, [Batch, C, 1], [Batch, C, C], [1, C, C], (x, y, w) =>
                gpu.Tanh(gpu.TensorAdd(x, w)));
        }
    }

    /// <summary>
    /// The device argmax carries its indices as floats, exact only to 2^24. Past that, index 2^24 + 1 rounds to 2^24
    /// and ReduceMax's gradient would land on the element beside the max; such a reduction must take the exact path.
    /// </summary>
    [SkippableFact]
    public void A_max_over_more_than_2_pow_24_elements_sends_its_gradient_to_the_max()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            const int N = (1 << 24) + 2;   // the max sits at N - 1 = 2^24 + 1, which a float cannot hold
            var p = new Tensor<float>([1, N]);
            p.AsWritableSpan()[N - 1] = 1f;
            p.Gpu();
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(new[] { p }))
            {
                var m = gpu.ReduceMax(p, new[] { 1 }, keepDims: false);
                gpu.ReduceMean(gpu.TensorMultiply(m, m), new[] { 0 }, keepDims: false);
                plan = scope.CompileTraining(new[] { p });
            }
            using (plan)
            {
                ((CompiledTrainingPlan<float>)plan).DisableGraphStep();
                plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0f);
                plan.Step();
                plan.Step();
                var g = plan.Gradients[0].ToArray();
                Assert.Equal(2f, g[N - 1]);   // d(m^2)/dm at the max, m = 1
                Assert.Equal(0f, g[N - 2]);
            }
        }
    }

    /// <summary>
    /// A compiled step's transient scratch is shared by its actions: a deeper model of the same layers holds no more
    /// of it. Keyed per action, it was kept for every action for the plan's life (24 GroupNorm backwards on
    /// [32,256,256] held ~3.2 GiB) - device memory that grew with depth for no reason.
    /// </summary>
    [SkippableFact]
    public void Transient_scratch_does_not_grow_with_depth()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            var pool = gpu.CreateScratchPool();
            int Slots() => pool.Transient.Count;
            var x = Rand([Batch, Inputs], 31, 1f);
            var y = Rand([Hidden, Inputs], 32, 1f);
            var expected = ((IEngine)gpu).PairwiseDistanceSquared(x, y).ToArray();   // unpooled
            // The compiled step's resident path, as CompiledTrainingPlan runs it: one scratch action per op.
            var outerPool = DirectGpuTensorEngine.EnterScratchPool(pool);
            gpu.SuspendActivationEviction();
            try
            {
                using (gpu.EnterCompiledCapturePath())
                {
                    int afterOne = 0;
                    const int Depth = 6;
                    for (int action = 0; action < Depth; action++)
                    {
                        gpu.SetCurrentScratchAction(action);
                        var d = ((IEngine)gpu).PairwiseDistanceSquared(x, y).ToArray();
                        for (int i = 0; i < expected.Length; i++)
                            Assert.True(Math.Abs(d[i] - expected[i]) <= 1e-4f * Math.Max(1f, Math.Abs(expected[i])),
                                $"action {action}: d[{i}] {d[i]} != unpooled {expected[i]} (a shared slot was not re-zeroed?)");
                        if (action == 0) afterOne = Slots();
                    }
                    Assert.True(afterOne > 0, "the op drew no transient scratch, so the test proves nothing");
                    // The claim itself, on every backend: six actions of the same op hold what one of them holds.
                    Assert.Equal(afterOne, Slots());
                    // A pooled slot is a size class larger than the request; what an op gets is exactly its length
                    // (a dropout mask downloads its buffer into the returned vector).
                    gpu.SetCurrentScratchAction(Depth);
                    var mask = ((IEngine)gpu).GenerateDropoutMask<float>(5, 0.5f, 2f, 7);
                    Assert.Equal(5, mask.Length);
                    // A scratch of another length (RentTransientScratch): where views are free (CUDA, HIP) a slot is
                    // one per local index, grown to the largest request, and the mask's 5 elements are a view of the
                    // slot the distances used. Elsewhere a view can be refused or allocate, so a slot is keyed by
                    // its exact length and the new length takes one slot, which later actions of that length share.
                    // This asserted the first case alone and failed on OpenCL (12 slots for 11).
                    bool freeViews = gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.IGpuBufferViews { ViewsAreFreeAtAnyOffset: true };
                    int withMask = freeViews ? afterOne : afterOne + 1;
                    Assert.Equal(withMask, Slots());
                    gpu.SetCurrentScratchAction(Depth + 1);
                    Assert.Equal(5, ((IEngine)gpu).GenerateDropoutMask<float>(5, 0.5f, 2f, 8).Length);
                    gpu.SetCurrentScratchAction(-1);
                    Assert.Equal(withMask, Slots());
                }
            }
            finally
            {
                gpu.ResumeActivationEviction();
                DirectGpuTensorEngine.RestoreScratchPool(outerPool);
                pool.Release();
            }
        }
    }

    /// <summary>
    /// A transient slot is one buffer per local index, grown to the largest request any action makes there (DCGAN's BF16
    /// step held 35 size-class buffers for its convolution operands). Each caller still gets exactly its length. A slot
    /// that outgrows its buffer frees the old one while no captured graph of the plan can name it, and keeps it until the
    /// graphs are destroyed otherwise.
    /// </summary>
    [SkippableFact]
    public void Transient_slot_grows_to_the_largest_request_and_retires_the_old_buffer_safely()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            var backend = gpu.GetBackend()!;
            Skip.IfNot(backend is AiDotNet.Tensors.Engines.DirectGpu.IGpuBufferViews { ViewsAreFreeAtAnyOffset: true },
                "The backend keys transient scratch by exact length.");
            var pool = gpu.CreateScratchPool();
            var outerPool = DirectGpuTensorEngine.EnterScratchPool(pool);
            gpu.SuspendActivationEviction();
            try
            {
                using (gpu.EnterCompiledCapturePath())
                {
                    int[] lengths = { 100, 5000, 300, 50000 };
                    for (int action = 0; action < lengths.Length; action++)
                    {
                        gpu.SetCurrentScratchAction(action);
                        // The last request comes while a graph may name the pool's buffers.
                        if (action == lengths.Length - 1) pool.GraphsHoldBuffers = true;
                        var buffer = gpu.RentTransientScratch(backend, lengths[action]);
                        Assert.Equal(lengths[action], buffer.Size);
                        Assert.Single(pool.Transient);
                        foreach (var slot in pool.Transient.Values) Assert.True(slot.Size >= lengths[action]);
                        // Outgrown with no graph: the 100-element buffer was freed, not kept.
                        if (action < lengths.Length - 1) Assert.Equal(0, pool.RetiredTransientCount);
                    }
                    gpu.SetCurrentScratchAction(-1);
                    Assert.Equal(1, pool.RetiredTransientCount);   // the 5000-element buffer a graph could name
                    pool.GraphsHoldBuffers = false;                 // the plan destroyed its graphs
                    Assert.Equal(0, pool.RetiredTransientCount);
                }
            }
            finally
            {
                gpu.ResumeActivationEviction();
                DirectGpuTensorEngine.RestoreScratchPool(outerPool);
                pool.Release();
            }
        }
    }

    /// <summary>
    /// Retiring a plan whose graph ran lands the PARAMETERS' gradients on the host and nothing else. Every
    /// intermediate gradient shares pooled backing arrays with them, and a host read of an array downloaded every
    /// resident member on it: disposing N-BEATS's plans read ~800 MB back at the end of every GPU Train (AiDotNet#1804).
    /// The readback at retirement is bounded by the parameter gradients now, and those still hold the last step's
    /// values - whether the plan retires its graph by Dispose or keeps training eagerly after DisableGraphStep (which
    /// retires through RollBackCaptureResidency, not LandGradientsOnHost).
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Retiring_a_replayed_plan_reads_back_only_the_parameter_gradients(bool viaDisableGraphStep)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(TryCudaCapture(gpu), "Whole-step graph capture is CUDA-only or disabled.");
            const int Wide = 512;   // intermediates far larger than the parameters
            var x = Rand([Inputs, Wide], 21, 1f);
            var y = Rand([Hidden, Wide], 22, 1f);
            var w1 = Rand([Hidden, Inputs], 23, 0.3f);
            var w2 = Rand([Hidden, Hidden], 24, 0.3f);
            w1.Gpu(); w2.Gpu();
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(new[] { w1, w2 }))
            {
                var h = gpu.Tanh(gpu.TensorMatMul(w1, x));
                var o = gpu.Tanh(gpu.TensorMatMul(w2, h));
                var diff = gpu.TensorSubtract(o, y);
                gpu.ReduceMean(gpu.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
                plan = scope.CompileTraining(new[] { w1, w2 });
            }
            var concrete = (CompiledTrainingPlan<float>)plan;
            plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
            for (int s = 0; s < Steps; s++) { FeedBatch(x, y, s); plan.Step(); }
            Assert.True(concrete.GraphCaptureFailureReason is null, "capture failed: " + concrete.GraphCaptureFailureReason);
            AssertGraphCaptured(concrete);
            var gradients = plan.Gradients;
            long parameterBytes = gradients.Sum(g => (long)g.Length * sizeof(float));
            long before = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.ReadbackBytes;
            if (viaDisableGraphStep) concrete.DisableGraphStep();
            else plan.Dispose();
            long readBack = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.ReadbackBytes - before;
            Assert.True(readBack <= parameterBytes + 1024,
                $"retiring the graph read back {readBack} bytes; the parameter gradients are {parameterBytes}");
            Assert.All(gradients, g => Assert.Contains(g.ToArray(), v => v != 0f));
            if (viaDisableGraphStep) plan.Dispose();
        }
    }

    /// <summary>
    /// Plans trained from several threads on ONE engine train exactly as each does alone, with every step followed by
    /// the engine-wide weight-cache invalidation a fused training session issues. That invalidation freed the weight
    /// buffers another thread had just updated on the device and was about to read, and the steps shared the engine's
    /// scratch pool and caches: concurrent GPU Autoformer faulted with CUDA 700 (AiDotNet#1804).
    /// </summary>
    [SkippableFact]
    public void Plans_trained_concurrently_on_one_engine_train_as_they_do_alone()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            // afterFirstStep: the concurrent run's rendezvous, so every plan has stepped before any plan's second step
            // and the remaining steps overlap (Parallel.For guarantees no overlap).
            float[] Train(int seed, System.Threading.Barrier? afterFirstStep = null)
            {
                var x = Rand([Inputs, 64], seed, 1f);
                var y = Rand([Hidden, 64], seed + 1, 1f);
                var w = Rand([Hidden, Inputs], seed + 2, 0.3f);
                w.Gpu();
                ICompiledTrainingPlan<float> plan;
                using (var scope = GraphMode.EnableTraining(new[] { w }))
                {
                    var h = gpu.Tanh(gpu.TensorMatMul(w, x));
                    var shifted = gpu.TensorSubtract(h, gpu.ReduceMax(h, new[] { 0 }, keepDims: true));
                    var diff = gpu.TensorSubtract(shifted, y);
                    gpu.ReduceMean(gpu.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
                    plan = scope.CompileTraining(new[] { w });
                }
                using (plan)
                {
                    plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                    for (int s = 0; s < 3 * Steps; s++)
                    {
                        FeedBatch(x, y, s);
                        plan.Step();
                        gpu.InvalidateAllWeightCaches();   // as FusedTrainingSession does after every fused step
                        if (s == 0 && afterFirstStep is not null)
                            Assert.True(afterFirstStep.SignalAndWait(TimeSpan.FromMinutes(2)), "the other plans never reached their first step");
                    }
                }
                return w.ToArray();
            }
            int[] seeds = { 101, 202, 303, 404 };
            var alone = seeds.Select(s => Train(s)).ToArray();
            var together = new float[seeds.Length][];
            var errors = new System.Collections.Concurrent.ConcurrentBag<Exception>();
            using var rendezvous = new System.Threading.Barrier(seeds.Length);
            var tasks = Enumerable.Range(0, seeds.Length).Select(i => System.Threading.Tasks.Task.Factory.StartNew(() =>
            {
                try { together[i] = Train(seeds[i], rendezvous); }
                catch (Exception ex)
                {
                    errors.Add(ex);
                    // A plan that fails before the rendezvous must not leave the others waiting for it.
                    try { rendezvous.RemoveParticipant(); } catch (InvalidOperationException) { }
                }
            }, System.Threading.Tasks.TaskCreationOptions.LongRunning)).ToArray();
            Assert.True(System.Threading.Tasks.Task.WaitAll(tasks, TimeSpan.FromMinutes(5)), "the concurrent plans did not finish");
            Assert.True(errors.IsEmpty, string.Join(" | ", errors.Select(e => e.GetType().Name + ": " + e.Message)));
            for (int i = 0; i < seeds.Length; i++)
                for (int k = 0; k < alone[i].Length; k++)
                    Assert.True(Math.Abs(alone[i][k] - together[i][k]) <= 1e-4f * Math.Max(1f, Math.Abs(alone[i][k])),
                        $"plan {i}: w[{k}] trained concurrently {together[i][k]} != alone {alone[i][k]}");
        }
    }

    /// <summary>
    /// Disposing a plan whose graph ran reads nothing back: each parameter gradient keeps its last value on the device
    /// in a buffer of its own, as PyTorch keeps <c>.grad</c>, and a later host read downloads it. Landing them cost
    /// N-BEATS ~220 ms (96 MB) at the end of every GPU Train (AiDotNet#1804). The values read after Dispose must be the
    /// ones the plan held: an identical run read before its Dispose is the reference.
    /// </summary>
    [SkippableFact]
    public void Disposing_a_replayed_plan_keeps_the_parameter_gradients_on_the_device()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(TryCudaCapture(gpu), "Whole-step graph capture is CUDA-only or disabled.");
            (float[][] Gradients, long DisposeReadback) Run(bool readBeforeDispose)
            {
                var x = Rand([Inputs, 512], 21, 1f);
                var y = Rand([Hidden, 512], 22, 1f);
                var w1 = Rand([Hidden, Inputs], 23, 0.3f);
                var w2 = Rand([Hidden, Hidden], 24, 0.3f);
                w1.Gpu(); w2.Gpu();
                ICompiledTrainingPlan<float> plan;
                using (var scope = GraphMode.EnableTraining(new[] { w1, w2 }))
                {
                    var h = gpu.Tanh(gpu.TensorMatMul(w1, x));
                    var o = gpu.Tanh(gpu.TensorMatMul(w2, h));
                    var diff = gpu.TensorSubtract(o, y);
                    gpu.ReduceMean(gpu.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
                    plan = scope.CompileTraining(new[] { w1, w2 });
                }
                var concrete = (CompiledTrainingPlan<float>)plan;
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                for (int s = 0; s < Steps; s++) { FeedBatch(x, y, s); plan.Step(); }
                AssertGraphCaptured(concrete);
                var gradients = plan.Gradients;
                float[][]? early = readBeforeDispose ? gradients.Select(g => g.ToArray()).ToArray() : null;
                long before = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.ReadbackBytes;
                plan.Dispose();
                long readBack = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.ReadbackBytes - before;
                return (early ?? gradients.Select(g => g.ToArray()).ToArray(), readBack);
            }
            var reference = Run(readBeforeDispose: true);
            var handedOff = Run(readBeforeDispose: false);
            Assert.True(handedOff.DisposeReadback < 1024, $"Dispose read back {handedOff.DisposeReadback} bytes");
            Assert.All(handedOff.Gradients, g => Assert.Contains(g, v => v != 0f));
            for (int p = 0; p < reference.Gradients.Length; p++)
                for (int i = 0; i < reference.Gradients[p].Length; i++)
                    Assert.True(Math.Abs(reference.Gradients[p][i] - handedOff.Gradients[p][i]) <= 1e-5f,
                        $"grad {p}[{i}] read after Dispose {handedOff.Gradients[p][i]} != read before {reference.Gradients[p][i]}");
        }
    }

    /// <summary>
    /// A requested input gradient (AIDOTNET_COMPILED_INPUT_GRADS) is read through the leaf's <c>.Grad</c> after the
    /// step, like a parameter's gradient, so retiring a replayed plan must keep it too. Both retirement paths treated
    /// only the parameters' gradients as results: Dispose (LandGradientsOnHost) detached the leaf gradient from its
    /// array's pending download, and DisableGraphStep (RollBackCaptureResidency) unbound it without landing it, so a
    /// leaf gradient nobody had read yet came back as the host's stale values. The reference is an identical run
    /// that reads the leaf gradient before retiring the plan.
    /// </summary>
    [SkippableTheory]
    [InlineData(PlanRetirement.DisposeEager)]
    [InlineData(PlanRetirement.DisposeAfterReplay)]
    [InlineData(PlanRetirement.DisableGraphStepAfterReplay)]
    public void Retiring_a_gpu_plan_keeps_an_unread_requested_input_gradient(PlanRetirement retirement)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            bool replay = retirement != PlanRetirement.DisposeEager;
            // The eager case runs on every GPU backend: Dispose lands the results whenever the context is live.
            if (replay) Skip.IfNot(TryCudaCapture(gpu), "Whole-step graph capture is CUDA-only or disabled.");
            float[] Run(bool readBeforeRetiring)
            {
                var x = Rand([Inputs, 512], 21, 1f);
                var y = Rand([Hidden, 512], 22, 1f);
                var w1 = Rand([Hidden, Inputs], 23, 0.3f);
                var w2 = Rand([Hidden, Hidden], 24, 0.3f);
                w1.Gpu(); w2.Gpu();
                ICompiledTrainingPlan<float> plan;
                bool? previous = CompiledTrainingPlan<float>.CompiledInputGradientsForTests;
                CompiledTrainingPlan<float>.CompiledInputGradientsForTests = true;
                try
                {
                    using var scope = GraphMode.EnableTraining(new[] { w1, w2 });
                    var h = gpu.Tanh(gpu.TensorMatMul(w1, x));
                    var o = gpu.Tanh(gpu.TensorMatMul(w2, h));
                    var diff = gpu.TensorSubtract(o, y);
                    gpu.ReduceMean(gpu.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
                    plan = scope.CompileTraining(new[] { w1, w2 });
                }
                finally
                {
                    CompiledTrainingPlan<float>.CompiledInputGradientsForTests = previous;
                }
                var concrete = (CompiledTrainingPlan<float>)plan;
                try
                {
                    if (!replay) concrete.DisableGraphStep();
                    plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                    for (int s = 0; s < Steps; s++) { FeedBatch(x, y, s); plan.Step(); }
                    if (replay) AssertGraphCaptured(concrete);
                    if (x.Grad is not { } leafGradient)
                    {
                        Assert.Fail("the requested input leaf got no .Grad");
                        return Array.Empty<float>();
                    }
                    float[]? early = readBeforeRetiring ? leafGradient.ToArray() : null;
                    if (retirement == PlanRetirement.DisableGraphStepAfterReplay) concrete.DisableGraphStep();
                    else plan.Dispose();
                    if (early is not null) return early;
                    // The leaf may publish a new tensor at retirement; whatever .Grad holds now is what a reader gets.
                    var after = x.Grad ?? leafGradient;
                    return after.ToArray();
                }
                finally
                {
                    plan.Dispose();
                }
            }
            var reference = Run(readBeforeRetiring: true);
            var retired = Run(readBeforeRetiring: false);
            Assert.Contains(reference, v => v != 0f);
            Assert.Equal(reference.Length, retired.Length);
            for (int i = 0; i < reference.Length; i++)
                Assert.True(Math.Abs(reference[i] - retired[i]) <= 1e-5f,
                    $"x.Grad[{i}] read after {retirement} {retired[i]} != read before {reference[i]}");
        }
    }

    /// <summary>How a test retires a compiled plan.</summary>
    public enum PlanRetirement
    {
        /// <summary>Dispose a plan that trained eagerly (no captured graph).</summary>
        DisposeEager,
        /// <summary>Dispose a plan replaying a captured whole-step graph.</summary>
        DisposeAfterReplay,
        /// <summary>Retire a replaying plan's graph and keep the plan.</summary>
        DisableGraphStepAfterReplay,
    }

    /// <summary>
    /// L2 regularization must land where the optimizer reads each gradient. It used to be written on the device
    /// whenever the gradient and parameter merely HAD device buffers, while the optimizer reads the host gradient
    /// unless the device copy is current and the parameter is resident - with mixed residency the term was silently
    /// dropped for some parameters. Every residency pattern must now train identically.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void L2_regularization_trains_identically_whatever_each_parameters_residency(bool capture)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            // A smooth hidden activation. With ReLU, a pre-activation within float rounding of zero lands on different
            // sides of the kink in the GPU forward and the CPU oracle (measured: one hidden unit flipped at step 4 of
            // the all-device run, every per-parameter sum still agreeing to 1e-4) - noise the L2 check cannot tell
            // from a misplaced term.
            const FusedActivationType Smooth = FusedActivationType.Tanh;
            float[][] RunWith(bool[] resident)
            {
                var x = Rand([Batch, Inputs], 1, 1f);
                var y = Rand([Batch, Outputs], 2, 1f);
                var parameters = new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]), Rand([Hidden, Outputs], 4, 0.3f), new Tensor<float>([Outputs]) };
                for (int i = 0; i < parameters.Length; i++) if (resident[i]) parameters[i].Gpu();
                ICompiledTrainingPlan<float> plan;
                using (var scope = GraphMode.EnableTraining(parameters))
                {
                    Loss(gpu, x, y, parameters, composedMse: true, Smooth);
                    plan = scope.CompileTraining(parameters);
                }
                using (plan)
                {
                    if (!capture) ((CompiledTrainingPlan<float>)plan).DisableGraphStep();
                    plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                    plan.SetL2Regularization(0.05);
                    for (int s = 0; s < Steps; s++) { FeedBatch(x, y, s); plan.Step(); }
                }
                return parameters.Select(t => t.ToArray()).ToArray();
            }

            // Oracle: CPU tape gradients + 0.05*theta, stepped with textbook Adam (the plan's defaults).
            float[][] Reference()
            {
                var x = Rand([Batch, Inputs], 1, 1f);
                var y = Rand([Batch, Outputs], 2, 1f);
                var w = new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]), Rand([Hidden, Outputs], 4, 0.3f), new Tensor<float>([Outputs]) };
                var m = w.Select(t => new double[t.Length]).ToArray();
                var v = w.Select(t => new double[t.Length]).ToArray();
                for (int s = 0; s < Steps; s++)
                {
                    FeedBatch(x, y, s);
                    var g = CpuTapeGradients(x, y, w, composedMse: true, Smooth);
                    int t = s + 1;
                    for (int p = 0; p < w.Length; p++)
                    {
                        var theta = w[p].ToArray();
                        for (int i = 0; i < theta.Length; i++)
                        {
                            double gi = g[p][i] + 0.05 * theta[i];
                            m[p][i] = 0.9 * m[p][i] + 0.1 * gi;
                            v[p][i] = 0.999 * v[p][i] + 0.001 * gi * gi;
                            double update = 1e-2 * (m[p][i] / (1 - Math.Pow(0.9, t))) / (Math.Sqrt(v[p][i] / (1 - Math.Pow(0.999, t))) + 1e-8);
                            w[p][i] = (float)(theta[i] - update);
                        }
                    }
                }
                return w.Select(t => t.ToArray()).ToArray();
            }

            var expected = Reference();
            foreach (var pattern in new[] { new[] { true, true, true, true }, new[] { true, false, true, false }, new[] { false, true, false, true }, new[] { false, false, false, false } })
            {
                var actual = RunWith(pattern);
                for (int p = 0; p < expected.Length; p++)
                    for (int i = 0; i < expected[p].Length; i++)
                        Assert.True(Math.Abs(expected[p][i] - actual[p][i]) <= 1e-4f,
                            $"residency [{string.Join(",", pattern)}] capture={capture}: param {p}[{i}] {actual[p][i]} != reference {expected[p][i]}");
            }
        }
    }

    /// <summary>
    /// The state the residency theory cannot reach through a public flow (the eager step detaches a stale device
    /// gradient before backward; a replay keeps gradient versions current): a gradient bound to a device copy that is
    /// NOT current while both tensors have buffers. The optimizer reads the host gradient then, so the term must land
    /// there - the old rule wrote it into the stale device copy and the step trained without L2.
    /// </summary>
    [SkippableFact]
    public void L2_lands_in_the_host_gradient_when_the_device_copy_is_stale()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            var x = Rand([Batch, Inputs], 1, 1f);
            var y = Rand([Batch, Outputs], 2, 1f);
            var parameters = new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]), Rand([Hidden, Outputs], 4, 0.3f), new Tensor<float>([Outputs]) };
            foreach (var t in parameters) t.Gpu();
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                Loss(gpu, x, y, parameters, composedMse: true);
                plan = scope.CompileTraining(parameters);
            }
            using (plan)
            {
                var compiled = (CompiledTrainingPlan<float>)plan;
                compiled.DisableGraphStep();
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                plan.SetL2Regularization(0.05);
                FeedBatch(x, y, 0);
                plan.Step();

                var backend = gpu.GetBackend()!;
                var before = new float[plan.Gradients.Length][];
                for (int p = 0; p < plan.Gradients.Length; p++)
                {
                    var g = plan.Gradients[p];
                    Assert.NotNull(parameters[p].TryGetGpuBuffer());
                    before[p] = g.ToArray();
                    g._gpuBuffer?.Dispose();
                    g._gpuBuffer = backend.AllocateBuffer(new float[g.Length]);
                    g._gpuBackend = backend;
                    g._gpuBufferVersion = -1;   // bound, but not the current value
                }
                typeof(CompiledTrainingPlan<float>)
                    .GetMethod("ApplyL2Regularization", BindingFlags.NonPublic | BindingFlags.Instance)!
                    .Invoke(compiled, null);

                for (int p = 0; p < plan.Gradients.Length; p++)
                {
                    var g = plan.Gradients[p];
                    var theta = parameters[p].ToArray();
                    var host = g.GetBackingArrayForCacheLookupUnsafe()!;
                    for (int i = 0; i < theta.Length; i++)
                        Assert.True(Math.Abs(before[p][i] + 0.05f * theta[i] - host[i]) <= 1e-6f,
                            $"grad {p}[{i}]: host {host[i]} != {before[p][i]} + 0.05*{theta[i]}");
                    Assert.NotEqual(g._gpuBufferVersion, g.GpuCacheVersion);   // the stale copy is not revived
                }
            }
        }
    }

    [SkippableFact]
    public void An_input_that_lost_its_captured_binding_does_not_replay_a_stale_batch()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false);
            var dropped = Train(gpu, capture: true, droppedTargetBinding: true);
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - dropped.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: loss {dropped.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - dropped.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: {dropped.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    [SkippableFact]
    public void An_input_bound_to_a_released_buffer_neither_blocks_capture_nor_corrupts_training()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false);
            var released = Train(gpu, capture: true, releasedInputBinding: true);
            Assert.True(released.ReplayedAGraph, "a released input binding kept the step from ever capturing");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - released.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: loss {released.Losses[s]:G6} != eager {eager.Losses[s]:G6}");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - released.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: {released.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
        }
    }

    /// <summary>
    /// The same oracle with AiDotNet's MSE composition (ReduceMean over (pred - y)^2), which is what
    /// NeuralNetwork.Train records. Its ReduceMeanBackward has to stay on the device inside the capture (a synchronous
    /// Fill made it fall to the CPU there - CUDA 906), and its x*x backward exposed the eager step's stale gradient
    /// accumulation (see Every_step_computes_the_tape_gradient).
    /// </summary>
    [SkippableFact]
    public void A_captured_step_with_a_composed_mean_loss_trains_exactly_like_the_eager_step()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");

            var eager = Train(gpu, capture: false, composedMse: true);
            var captured = Train(gpu, capture: true, composedMse: true);
            _output.WriteLine("eager    " + string.Join(" ", eager.Losses.Select(l => l.ToString("G6"))));
            _output.WriteLine("captured " + string.Join(" ", captured.Losses.Select(l => l.ToString("G6"))));

            Assert.True(eager.Losses.Skip(Steps / 2).Average() < eager.Losses.Take(Steps / 2).Average(), "the eager reference did not learn");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6} (captured {captured.StepStates[s]}, eager {eager.StepStates[s]})");
            for (int p = 0; p < eager.FinalWeights.Length; p++)
                for (int i = 0; i < eager.FinalWeights[p].Length; i++)
                    Assert.True(Math.Abs(eager.FinalWeights[p][i] - captured.FinalWeights[p][i]) <= 1e-5f,
                        $"param {p}[{i}]: captured {captured.FinalWeights[p][i]} != eager {eager.FinalWeights[p][i]}");
            Assert.True(captured.ReplayedAGraph, "the captured plan is not replaying a graph after warm-up");
        }
    }

    /// <summary>
    /// Ground truth, independent of every GPU path: at each step the compiled plan's parameter gradients must equal a
    /// CPU-engine GradientTape's gradients at the same weights and batch. "Captured equals eager" is not enough on its
    /// own - the eager step used to accumulate each step's gradient onto the previous step's cached device copy, so
    /// both sides of that comparison were wrong together.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, false, 0.0)]
    [InlineData(false, true, 0.0)]
    [InlineData(true, false, 0.0)]
    [InlineData(true, true, 0.0)]
    // L2 regularization (AiDotNet's optimizer default is 0.01): the plan must add strength * theta to each gradient.
    [InlineData(false, true, 0.05)]
    [InlineData(true, true, 0.05)]
    public void Every_step_computes_the_tape_gradient(bool capture, bool composedMse, double l2)
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            if (capture)
            {
                Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                    "Whole-step graph capture is CUDA-only.");
                Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                    "Graph capture is disabled for this process.");
            }
            var x = Rand([Batch, Inputs], 1, 1f);
            var y = Rand([Batch, Outputs], 2, 1f);
            var parameters = new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]), Rand([Hidden, Outputs], 4, 0.3f), new Tensor<float>([Outputs]) };
            foreach (var p in parameters) p.Gpu();

            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                Loss(gpu, x, y, parameters, composedMse);
                plan = scope.CompileTraining(parameters);
            }
            using (plan)
            {
                var concrete = (CompiledTrainingPlan<float>)plan;
                if (!capture) concrete.DisableGraphStep();
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                plan.SetL2Regularization(l2);
                var gradients = (Tensor<float>[])typeof(CompiledTrainingPlan<float>)
                    .GetField("_gradients", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(concrete)!;
                for (int s = 0; s < Steps; s++)
                {
                    FeedBatch(x, y, s);
                    var expected = CpuTapeGradients(x, y, parameters, composedMse);
                    for (int p = 0; p < parameters.Length; p++)
                    {
                        var theta = parameters[p].ToArray();   // the pre-step weights the L2 term is taken at
                        for (int i = 0; i < expected[p].Length; i++) expected[p][i] += (float)l2 * theta[i];
                    }
                    plan.Step();
                    for (int p = 0; p < parameters.Length; p++)
                    {
                        var actual = gradients[p].TryGetGpuBuffer() is { } buffer
                            ? gpu.GetBackend()!.DownloadBuffer(buffer)
                            : gradients[p].ToArray();
                        double diff = 0, norm = 0;
                        for (int i = 0; i < expected[p].Length; i++)
                        {
                            double d = actual[i] - expected[p][i];
                            diff += d * d; norm += (double)expected[p][i] * expected[p][i];
                        }
                        Assert.True(Math.Sqrt(diff) <= 1e-3 * Math.Sqrt(norm) + 1e-6,
                            $"step {s}, param {p}: |plan - tape| = {Math.Sqrt(diff):G4}, |tape| = {Math.Sqrt(norm):G4}");
                    }
                }
                if (capture)
                {
                    // A capture that failed falls back to eager and would agree trivially.
                    var exec = (IntPtr)typeof(CompiledTrainingPlan<float>)
                        .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(concrete)!;
                    Assert.True(exec != IntPtr.Zero, "no graph was captured, so the capture rows compared eager with eager");
                }
            }
        }
    }

    /// <summary>
    /// The tape ground truth for gradients that receive two contributions per step: the hidden activation feeds two
    /// layers and the output weight is shared by a fused linear and a plain matmul. In a resident GPU step the backward
    /// GEMMs write straight into the gradient buffers, overwriting on a buffer's first contribution of the step and
    /// adding on the later one (GEMM beta 0 / 1); a step that overwrote where it should add, or added onto the previous
    /// step's stale gradient, would still agree with its own eager twin, so only the tape can catch it.
    /// <para>The residual network covers the plan's other shortcut: a residual branch's output is used only by the
    /// add, so its gradient buffer IS the add's output gradient (no copy), while the residual stream's gets a copy
    /// plus the branch's contribution. The wide log-softmax network covers the step's pooled scratch: a log-softmax
    /// over more classes than the fused kernel takes is composed from row reductions whose scratch buffers the step
    /// reuses every replay.</para>
    /// </summary>
    [SkippableTheory]
    [InlineData(false, TwoPathNetwork.SharedWeightAndFanOut)]
    [InlineData(true, TwoPathNetwork.SharedWeightAndFanOut)]
    [InlineData(false, TwoPathNetwork.Residual)]
    [InlineData(true, TwoPathNetwork.Residual)]
    [InlineData(false, TwoPathNetwork.WideLogSoftmax)]
    [InlineData(true, TwoPathNetwork.WideLogSoftmax)]
    [InlineData(false, TwoPathNetwork.ResidualLayerNorm)]
    [InlineData(true, TwoPathNetwork.ResidualLayerNorm)]
    [InlineData(false, TwoPathNetwork.SharedBias)]
    [InlineData(true, TwoPathNetwork.SharedBias)]
    [InlineData(false, TwoPathNetwork.SoftmaxCrossEntropy)]
    [InlineData(true, TwoPathNetwork.SoftmaxCrossEntropy)]
    [InlineData(false, TwoPathNetwork.StandaloneRelu)]
    [InlineData(true, TwoPathNetwork.StandaloneRelu)]
    [InlineData(false, TwoPathNetwork.Pooling)]
    [InlineData(true, TwoPathNetwork.Pooling)]
    [InlineData(false, TwoPathNetwork.PreNormResidualStream)]
    [InlineData(true, TwoPathNetwork.PreNormResidualStream)]
    [InlineData(false, TwoPathNetwork.ResidualReadAfterFanOut)]
    [InlineData(true, TwoPathNetwork.ResidualReadAfterFanOut)]
    [InlineData(false, TwoPathNetwork.MeanAroundKeptAxis)]
    [InlineData(true, TwoPathNetwork.MeanAroundKeptAxis)]
    [InlineData(false, TwoPathNetwork.MaxPool)]
    [InlineData(true, TwoPathNetwork.MaxPool)]
    public void Every_step_computes_the_tape_gradient_through_the_gpu_step_shortcuts(bool capture, TwoPathNetwork network)
    {
        Func<IEngine, Tensor<float>, Tensor<float>, Tensor<float>[], Tensor<float>> loss = network switch
        {
            TwoPathNetwork.Residual => ResidualLoss,
            TwoPathNetwork.WideLogSoftmax => WideLogSoftmaxLoss,
            TwoPathNetwork.ResidualLayerNorm => ResidualLayerNormLoss,
            TwoPathNetwork.SharedBias => SharedBiasLoss,
            TwoPathNetwork.SoftmaxCrossEntropy => SoftmaxCrossEntropyLoss,
            TwoPathNetwork.StandaloneRelu => StandaloneReluLoss,
            TwoPathNetwork.Pooling => PoolingLoss,
            TwoPathNetwork.PreNormResidualStream => PreNormResidualStreamLoss,
            TwoPathNetwork.ResidualReadAfterFanOut => ResidualReadAfterFanOutLoss,
            TwoPathNetwork.MeanAroundKeptAxis => MeanAroundKeptAxisLoss,
            TwoPathNetwork.MaxPool => MaxPoolLoss,
            _ => SharedLoss,
        };
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            if (capture)
            {
                Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                    "Whole-step graph capture is CUDA-only.");
                Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                    "Graph capture is disabled for this process.");
            }
            var x = Rand([Batch, Inputs], 1, 1f);
            var y = Rand([Batch, Outputs], 2, 1f);
            var parameters = network switch
            {
                TwoPathNetwork.Residual => new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]),
                    Rand([Hidden, Hidden], 6, 0.3f), Rand([Hidden], 7, 0.1f), Rand([Hidden, Outputs], 4, 0.3f), Rand([Outputs], 5, 0.1f) },
                TwoPathNetwork.SharedBias => new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]),
                    Rand([Hidden, Outputs], 4, 0.3f), Rand([Outputs], 5, 0.1f), Rand([Hidden, Outputs], 6, 0.3f) },
                TwoPathNetwork.ResidualLayerNorm => new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]),
                    Ones(Hidden, 8, 0.2f), Rand([Hidden], 9, 0.1f), Rand([Hidden, Outputs], 4, 0.3f), Rand([Outputs], 5, 0.1f) },
                TwoPathNetwork.StandaloneRelu => new[] { Rand([Inputs, Hidden], 3, 0.3f), Rand([Hidden], 10, 0.1f),
                    Rand([Hidden, Hidden], 6, 0.3f), Rand([Hidden], 7, 0.1f), Rand([Hidden, Outputs], 4, 0.3f), Rand([Outputs], 5, 0.1f),
                    Rand([Hidden, Outputs], 11, 0.3f) },
                TwoPathNetwork.MaxPool => new[] { Rand([Inputs, Hidden], 3, 0.3f), Rand([Hidden], 10, 0.1f),
                    Rand([Hidden / 4, Outputs], 4, 0.3f), Rand([Outputs], 5, 0.1f) },
                TwoPathNetwork.MeanAroundKeptAxis => new[] { Rand([Inputs, Hidden], 3, 0.3f), Rand([Hidden], 10, 0.1f),
                    Rand([Hidden, Outputs], 4, 0.3f) },
                TwoPathNetwork.ResidualReadAfterFanOut => new[] { Rand([Inputs, Hidden], 3, 0.3f), Rand([Hidden], 10, 0.1f),
                    Rand([Hidden, Hidden], 6, 0.3f), Rand([Hidden], 7, 0.1f), Rand([Hidden, Hidden], 12, 0.3f), Rand([Hidden], 13, 0.1f),
                    Rand([Hidden, Outputs], 4, 0.3f), Rand([Outputs], 5, 0.1f), Rand([Hidden, Outputs], 11, 0.3f) },
                TwoPathNetwork.PreNormResidualStream => new[] { Rand([Inputs, Hidden], 3, 0.3f), Rand([Hidden], 10, 0.1f),
                    Ones(Hidden, 8, 0.2f), Rand([Hidden], 9, 0.1f), Rand([Hidden, Hidden], 6, 0.3f), Rand([Hidden], 7, 0.1f),
                    Rand([Hidden, Hidden], 12, 0.3f), Rand([Hidden], 13, 0.1f), Rand([Hidden, Outputs], 4, 0.3f), Rand([Outputs], 5, 0.1f) },
                TwoPathNetwork.Pooling => new[] { Rand([Inputs, Hidden], 3, 0.3f), Rand([Hidden], 10, 0.1f),
                    Rand([8, Outputs], 4, 0.3f), Rand([Outputs], 5, 0.1f), Rand([6, Outputs], 11, 0.3f) },
                TwoPathNetwork.WideLogSoftmax => new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]),
                    Rand([Hidden, WideClasses], 6, 0.3f), Rand([WideClasses], 7, 0.1f), Rand([WideClasses, Outputs], 4, 0.1f), Rand([Outputs], 5, 0.1f) },
                _ => new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]), Rand([Hidden, Outputs], 4, 0.3f), Rand([Outputs], 5, 0.1f) },
            };
            foreach (var p in parameters) p.Gpu();

            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                loss(gpu, x, y, parameters);
                plan = scope.CompileTraining(parameters);
            }
            using (plan)
            {
                var concrete = (CompiledTrainingPlan<float>)plan;
                if (!capture) concrete.DisableGraphStep();
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                var gradients = typeof(CompiledTrainingPlan<float>)
                    .GetField("_gradients", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(concrete) as Tensor<float>[]
                    ?? throw new InvalidOperationException("CompiledTrainingPlan._gradients was not found.");
                for (int s = 0; s < Steps; s++)
                {
                    FeedBatch(x, y, s);
                    var expected = CpuTapeGradients(x, y, parameters, loss);
                    plan.Step();
                    for (int p = 0; p < parameters.Length; p++)
                    {
                        var actual = gradients[p].TryGetGpuBuffer() is { } buffer && gpu.GetBackend() is { } backend
                            ? backend.DownloadBuffer(buffer)
                            : gradients[p].ToArray();
                        double diff = 0, norm = 0;
                        for (int i = 0; i < expected[p].Length; i++)
                        {
                            double d = actual[i] - expected[p][i];
                            diff += d * d; norm += (double)expected[p][i] * expected[p][i];
                        }
                        Assert.True(norm > 0, $"step {s}, param {p}: the tape gradient is zero, so the comparison proves nothing");
                        Assert.True(Math.Sqrt(diff) <= 1e-3 * Math.Sqrt(norm) + 1e-6,
                            $"step {s}, param {p}: |plan - tape| = {Math.Sqrt(diff):G4}, |tape| = {Math.Sqrt(norm):G4}");
                    }
                }
                if (capture)
                {
                    var exec = typeof(CompiledTrainingPlan<float>)
                        .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(concrete);
                    Assert.True(exec is IntPtr handle && handle != IntPtr.Zero,
                        "no graph was captured, so the capture row compared eager with eager");
                }
            }
        }
    }

    /// <summary>MSE of <c>FusedLinear(h, w2, b2) + h · w2</c> with <c>h = ReLU(x · w0 + b0)</c>: h and w2 each get two
    /// gradient contributions per step.</summary>
    private static Tensor<float> SharedLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU);
        var pred = e.TensorAdd(e.FusedLinear(h, w[2], w[3], FusedActivationType.None), e.TensorMatMul(h, w[2]));
        return e.TensorMSELoss(pred, y);
    }

    /// <summary>MSE of a residual block's projection: <c>r = h + ReLU(h · w2 + b2)</c>, <c>pred = r · w4 + b4</c>, with
    /// <c>h = ReLU(x · w0 + b0)</c>.</summary>
    private static Tensor<float> ResidualLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU);
        var r = e.TensorAdd(h, e.FusedLinear(h, w[2], w[3], FusedActivationType.ReLU));
        return e.TensorMSELoss(e.FusedLinear(r, w[4], w[5], FusedActivationType.None), y);
    }

    // Wider than DirectGpuTensorEngine's fused log-softmax row limit (256), so the GPU step composes it from row
    // reductions whose scratch comes from the step's pool.
    private const int WideClasses = 300;

    /// <summary>MSE of a projection of <c>LogSoftmax(h · w2 + b2)</c> over <see cref="WideClasses"/> classes, with
    /// <c>h = ReLU(x · w0 + b0)</c>.</summary>
    private static Tensor<float> WideLogSoftmaxLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU);
        var logProbabilities = e.TensorLogSoftmax(e.FusedLinear(h, w[2], w[3], FusedActivationType.None), 1);
        return e.TensorMSELoss(e.FusedLinear(logProbabilities, w[4], w[5], FusedActivationType.None), y);
    }

    /// <summary>MSE of a projection of two residual blocks sharing one LayerNorm, <c>r = h + LN(h)</c> and
    /// <c>s = r + LN(r)</c>, with <c>h = ReLU(x · w0 + b0)</c>: each LayerNorm input gets its own and the residual's
    /// gradient, and the shared gamma and beta two contributions each (overwrite, then add).</summary>
    private static Tensor<float> ResidualLayerNormLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU);
        var r = e.TensorAdd(h, e.LayerNorm(h, w[2], w[3], 1e-5, out _, out _));
        var s = e.TensorAdd(r, e.LayerNorm(r, w[2], w[3], 1e-5, out _, out _));
        return e.TensorMSELoss(e.FusedLinear(s, w[4], w[5], FusedActivationType.None), y);
    }

    /// <summary>MSE of <c>(h · w2 + b) + (h · w4 + b)</c> with <c>h = ReLU(x · w0 + b0)</c>: the two output layers share
    /// one bias, whose gradient is summed into its accumulator twice (overwrite, then add).</summary>
    private static Tensor<float> SharedBiasLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU);
        var pred = e.TensorAdd(e.FusedLinear(h, w[2], w[3], FusedActivationType.None),
            e.FusedLinear(h, w[4], w[3], FusedActivationType.None));
        return e.TensorMSELoss(pred, y);
    }

    // Zeroes the target's first row: an ignored row, which must count in neither the loss nor its denominator.
    private static readonly Tensor<float> IgnoreFirstRow = BuildIgnoreFirstRowMask();

    private static Tensor<float> BuildIgnoreFirstRowMask()
    {
        var mask = new Tensor<float>([Batch, Outputs]);
        for (int i = Outputs; i < mask.Length; i++) mask[i] = 1f;
        return mask;
    }

    /// <summary>TensorSoftmaxCrossEntropy of a two-layer classifier's logits against the batch's targets (soft and
    /// partly negative values, as FeedBatch draws them) with the first row ignored.</summary>
    private static Tensor<float> SoftmaxCrossEntropyLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU);
        var logits = e.FusedLinear(h, w[2], w[3], FusedActivationType.None);
        return e.TensorSoftmaxCrossEntropy(logits, e.TensorMultiply(y, IgnoreFirstRow));
    }

    /// <summary>MSE of <c>ReLU(ReLU(p) · w2 + b2) · w4 + b4 + p · w6</c> with <c>p = x · w0 + b0</c>, the ReLUs separate
    /// ops: the outer ReLU's input gradient is its accumulator's first contribution of the step (written straight
    /// in), while p's already holds the later matmul's contribution when the inner ReLU's backward runs (added).</summary>
    private static Tensor<float> StandaloneReluLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var p = e.FusedLinear(x, w[0], w[1], FusedActivationType.None);
        var c = e.TensorReLU(e.FusedLinear(e.TensorReLU(p), w[2], w[3], FusedActivationType.None));
        var pred = e.TensorAdd(e.FusedLinear(c, w[4], w[5], FusedActivationType.None), e.TensorMatMul(p, w[6]));
        return e.TensorMSELoss(pred, y);
    }

    /// <summary>MSE of <c>mean_1(r) · w2 + b2 + sum_2(r) · w4</c> with <c>r = ReLU(x · w0 + b0)</c> viewed as [batch, 6, 8]:
    /// the trailing-axis sum's gradient is r's first contribution (the broadcast writes it straight into the
    /// accumulator) and the middle-axis mean's is added on top.</summary>
    private static Tensor<float> PoolingLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var r = e.Reshape(e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU), new[] { Batch, 6, 8 });
        var mean = e.ReduceMean(r, new[] { 1 }, keepDims: false);
        var sum = e.ReduceSum(r, new[] { 2 }, keepDims: false);
        var pred = e.TensorAdd(e.FusedLinear(mean, w[2], w[3], FusedActivationType.None),
            e.FusedLinear(sum, w[4], w[3], FusedActivationType.None));
        return e.TensorMSELoss(pred, y);
    }

    /// <summary>MSE of a projection of two pre-norm residual blocks, <c>r1 = h + LN(h) · w4 + b5</c> and
    /// <c>r2 = r1 + LN(r1) · w6 + b7</c> (one LayerNorm shared), with <c>h = ReLU(x · w0 + b1)</c>: the residual stream feeds
    /// each add and the next LayerNorm, as a Transformer's does. On the GPU the stream's gradients share the adds' output
    /// gradient buffers (AliasMultiConsumerPassThroughs), the LayerNorms adding into them after the branches read them.</summary>
    private static Tensor<float> PreNormResidualStreamLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU);
        var r1 = e.TensorAdd(h, e.FusedLinear(e.LayerNorm(h, w[2], w[3], 1e-5, out _, out _), w[4], w[5], FusedActivationType.None));
        var r2 = e.TensorAdd(r1, e.FusedLinear(e.LayerNorm(r1, w[2], w[3], 1e-5, out _, out _), w[6], w[7], FusedActivationType.None));
        return e.TensorMSELoss(e.FusedLinear(r2, w[8], w[9], FusedActivationType.None), y);
    }

    /// <summary>MSE of <c>r · w6 + b7 + g · w8 + b7</c> with <c>f = h · w2 + b3</c>, <c>g = h · w4 + b5</c> recorded after f, and
    /// <c>r = h + f</c>, for <c>h = ReLU(x · w0 + b1)</c>: f's backward reads r's gradient AFTER g's adds h's contribution, so
    /// h's gradient must not share r's buffer (it would hand f a gradient with g's contribution in it).</summary>
    private static Tensor<float> ResidualReadAfterFanOutLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU);
        var f = e.FusedLinear(h, w[2], w[3], FusedActivationType.None);
        var g = e.FusedLinear(h, w[4], w[5], FusedActivationType.None);
        var r = e.TensorAdd(h, f);
        var pred = e.TensorAdd(e.FusedLinear(r, w[6], w[7], FusedActivationType.None), e.FusedLinear(g, w[8], w[7], FusedActivationType.None));
        return e.TensorMSELoss(pred, y);
    }

    /// <summary>MSE of <c>h · w2 + mean_{0,2}(h viewed as [batch, 6, 8])</c> with <c>h = ReLU(x · w0 + b1)</c>: a mean over a
    /// leading and a trailing block around one kept axis, as a convolution's bias gradient sums dY over N, H and W, used
    /// as the projection's bias. In a resident step that reduction runs as sum_around_kept.</summary>
    private static Tensor<float> MeanAroundKeptAxisLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU);
        var bias = e.ReduceMean(e.Reshape(h, new[] { Batch, Outputs, Hidden / Outputs }), new[] { 0, 2 }, keepDims: false);
        return e.TensorMSELoss(e.FusedLinear(h, w[2], bias, FusedActivationType.None), y);
    }

    /// <summary>MSE of a projection of a 2x2 max pool, <c>pool(h viewed as [batch, 3, 4, 4]) · w2 + b3</c> with
    /// <c>h = ReLU(x · w0 + b1)</c>: the pool's input gradient is its accumulator's first contribution, which on the GPU the
    /// per-window backward writes straight in (every cell: the winner's gradient, every other cell 0).</summary>
    private static Tensor<float> MaxPoolLoss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w)
    {
        var h = e.Reshape(e.FusedLinear(x, w[0], w[1], FusedActivationType.ReLU), new[] { Batch, 3, 4, 4 });
        // The int-index overload, as AiDotNet's pooling layer calls it: a compiled plan records it without indices.
        var pooled = e.MaxPool2DWithIndices(h, new[] { 2, 2 }, new[] { 2, 2 }, out _);
        return e.TensorMSELoss(e.FusedLinear(e.Reshape(pooled, new[] { Batch, Hidden / 4 }), w[2], w[3], FusedActivationType.None), y);
    }

    // A LayerNorm gain near one: 1 + noise.
    private static Tensor<float> Ones(int length, int seed, float noise)
    {
        var t = Rand([length], seed, noise);
        for (int i = 0; i < length; i++) t[i] += 1f;
        return t;
    }

    /// <summary>Networks whose gradients the compiled GPU step forms through a shortcut the eager tape does not take.</summary>
    public enum TwoPathNetwork
    {
        /// <summary>An activation feeding two layers; a weight shared by a linear and a matmul.</summary>
        SharedWeightAndFanOut,
        /// <summary>A residual block: the stream gets the add's gradient plus the branch's.</summary>
        Residual,
        /// <summary>A log-softmax over more classes than the fused kernel takes (pooled composed path).</summary>
        WideLogSoftmax,
        /// <summary>Residual blocks sharing a LayerNorm: its gradients written straight into their accumulators.</summary>
        ResidualLayerNorm,
        /// <summary>Two output layers sharing one bias: its gradient's column sums added into the accumulator.</summary>
        SharedBias,
        /// <summary>A classifier trained with the fused softmax cross-entropy (soft, negative and ignored targets).</summary>
        SoftmaxCrossEntropy,
        /// <summary>Separate ReLU ops: one gradient written into its accumulator, one added to an earlier contribution.</summary>
        StandaloneRelu,
        /// <summary>A middle-axis mean and a trailing-axis sum of one activation: broadcast gradients, written then added.</summary>
        Pooling,
        /// <summary>Two pre-norm residual blocks: the residual stream feeds each add and the next LayerNorm.</summary>
        PreNormResidualStream,
        /// <summary>A residual add whose branch is read after another consumer of the stream added into it.</summary>
        ResidualReadAfterFanOut,
        /// <summary>A mean around one kept axis (a convolution's bias-gradient shape), used as a bias.</summary>
        MeanAroundKeptAxis,
        /// <summary>A non-overlapping 2x2 max pool whose input gradient is a first contribution.</summary>
        MaxPool,
    }

    /// <summary>
    /// The same ground truth on the CPU engine, which AiDotNet's compiled training step uses whenever no GPU is
    /// selected: every step's plan gradient (plus the L2 term) must equal a fresh GradientTape's on that step's batch.
    /// </summary>
    [Theory]
    [InlineData(false, 0.0)]
    [InlineData(true, 0.0)]
    [InlineData(true, 0.05)]
    public void Every_cpu_step_computes_the_tape_gradient(bool composedMse, double l2)
    {
        var prior = AiDotNetEngine.Current;
        var cpu = new CpuEngine();
        try
        {
            AiDotNetEngine.Current = cpu;
            var x = Rand([Batch, Inputs], 1, 1f);
            var y = Rand([Batch, Outputs], 2, 1f);
            var parameters = new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]), Rand([Hidden, Outputs], 4, 0.3f), new Tensor<float>([Outputs]) };

            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                Loss(cpu, x, y, parameters, composedMse);
                plan = scope.CompileTraining(parameters);
            }
            using (plan)
            {
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                plan.SetL2Regularization(l2);
                var gradients = (Tensor<float>[])typeof(CompiledTrainingPlan<float>)
                    .GetField("_gradients", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(plan)!;
                // Reference Adam (Kingma & Ba, PyTorch defaults) on the tape gradients: the plan's weights must follow it.
                var m = parameters.Select(t => new double[t.Length]).ToArray();
                var v = parameters.Select(t => new double[t.Length]).ToArray();
                for (int s = 0; s < Steps; s++)
                {
                    FeedBatch(x, y, s);
                    var expected = CpuTapeGradients(x, y, parameters, composedMse);
                    var expectedWeights = new double[parameters.Length][];
                    for (int p = 0; p < parameters.Length; p++)
                    {
                        var theta = parameters[p].ToArray();
                        for (int i = 0; i < expected[p].Length; i++) expected[p][i] += (float)l2 * theta[i];
                        expectedWeights[p] = new double[theta.Length];
                        for (int i = 0; i < theta.Length; i++)
                        {
                            m[p][i] = 0.9 * m[p][i] + 0.1 * expected[p][i];
                            v[p][i] = 0.999 * v[p][i] + 0.001 * expected[p][i] * expected[p][i];
                            double mHat = m[p][i] / (1 - Math.Pow(0.9, s + 1)), vHat = v[p][i] / (1 - Math.Pow(0.999, s + 1));
                            expectedWeights[p][i] = theta[i] - 1e-2 * mHat / (Math.Sqrt(vHat) + 1e-8);
                        }
                    }
                    plan.Step();
                    for (int p = 0; p < parameters.Length; p++)
                    {
                        var w = parameters[p].ToArray();
                        for (int i = 0; i < w.Length; i++)
                            Assert.True(Math.Abs(w[i] - expectedWeights[p][i]) <= 1e-4,
                                $"step {s}, param {p}[{i}]: plan weight {w[i]} != reference Adam {expectedWeights[p][i]}");
                        var actual = gradients[p].ToArray();
                        double diff = 0, norm = 0;
                        for (int i = 0; i < expected[p].Length; i++)
                        {
                            double d = actual[i] - expected[p][i];
                            diff += d * d; norm += (double)expected[p][i] * expected[p][i];
                        }
                        Assert.True(Math.Sqrt(diff) <= 1e-3 * Math.Sqrt(norm) + 1e-6,
                            $"step {s}, param {p}: |plan - tape| = {Math.Sqrt(diff):G4}, |tape| = {Math.Sqrt(norm):G4}");
                    }
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }

    /// <summary>
    /// The L2 term and the global-norm clip in both orders, against references written out here: clip(g + l2*theta)
    /// for the Keras order (an L2 loss term under <c>clipnorm</c>) and clip(g) + l2*theta for PyTorch's
    /// (<c>clip_grad_norm_</c>, then <c>weight_decay</c> inside <c>step()</c>). The clip is the plan's PyTorch formula,
    /// <c>max_norm / (norm + 1e-6)</c> when below 1. Every step asserts the clip is active and that the two references
    /// differ by far more than the tolerance, so a plan that ignored the order cannot pass both rows.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, false, GradientRegularizationOrder.RegularizeThenClip)]
    [InlineData(false, false, GradientRegularizationOrder.ClipThenRegularize)]
    [InlineData(true, false, GradientRegularizationOrder.RegularizeThenClip)]
    [InlineData(true, false, GradientRegularizationOrder.ClipThenRegularize)]
    [InlineData(true, true, GradientRegularizationOrder.RegularizeThenClip)]
    [InlineData(true, true, GradientRegularizationOrder.ClipThenRegularize)]
    public void Every_step_adds_l2_on_the_chosen_side_of_the_clip(bool onGpu, bool capture, GradientRegularizationOrder order)
    {
        const double l2 = 0.05, maxNorm = 0.05;
        var prior = AiDotNetEngine.Current;
        DirectGpuTensorEngine? gpu = null;
        if (onGpu)
        {
            Skip.IfNot(TryGpu(out gpu) && gpu is not null, "GPU backend did not resolve.");
            if (capture)
            {
                Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                    "Whole-step graph capture is CUDA-only.");
                Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                    "Graph capture is disabled for this process.");
            }
        }
        IEngine engine = gpu is not null ? gpu : new CpuEngine();
        try
        {
            AiDotNetEngine.Current = engine;
            var x = Rand([Batch, Inputs], 1, 1f);
            var y = Rand([Batch, Outputs], 2, 1f);
            var parameters = new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]), Rand([Hidden, Outputs], 4, 0.3f), new Tensor<float>([Outputs]) };
            if (gpu is not null) foreach (var p in parameters) p.Gpu();

            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                Loss(engine, x, y, parameters, composedMse: true);
                plan = scope.CompileTraining(parameters);
            }
            using (plan)
            {
                var concrete = Assert.IsType<CompiledTrainingPlan<float>>(plan);
                if (!capture) concrete.DisableGraphStep();
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
                plan.SetMaxGradNorm(maxNorm);
                Assert.IsAssignableFrom<ICompiledTrainingPlanRegularizationOrder>(plan).SetL2Regularization(l2, order);
                var gradients = Assert.IsType<Tensor<float>[]>(typeof(CompiledTrainingPlan<float>)
                    .GetField("_gradients", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(concrete));
                for (int s = 0; s < Steps; s++)
                {
                    FeedBatch(x, y, s);
                    var tape = CpuTapeGradients(x, y, parameters, composedMse: true);
                    var theta = parameters.Select(t => t.ToArray()).ToArray();   // the pre-step weights
                    Assert.True(GlobalNorm(tape) > maxNorm, $"step {s}: the loss gradient is under the clip, so no row discriminates");
                    var keras = ClipLikeThePlan(AddL2(tape, theta, l2), maxNorm);
                    var torch = AddL2(ClipLikeThePlan(tape, maxNorm), theta, l2);
                    Assert.True(GlobalNorm(Subtract(keras, torch)) > 100 * 1e-3 * GlobalNorm(torch),
                        $"step {s}: the two orders agree, so the rows cannot tell them apart");
                    var expected = order == GradientRegularizationOrder.ClipThenRegularize ? torch : keras;
                    plan.Step();
                    for (int p = 0; p < parameters.Length; p++)
                    {
                        var actual = gpu is not null && gradients[p].TryGetGpuBuffer() is { } buffer && gpu.GetBackend() is { } backend
                            ? backend.DownloadBuffer(buffer)
                            : gradients[p].ToArray();
                        double diff = 0, norm = 0;
                        for (int i = 0; i < expected[p].Length; i++)
                        {
                            double d = actual[i] - expected[p][i];
                            diff += d * d; norm += expected[p][i] * expected[p][i];
                        }
                        Assert.True(Math.Sqrt(diff) <= 1e-3 * Math.Sqrt(norm) + 1e-6,
                            $"step {s}, param {p}, {order}: |plan - reference| = {Math.Sqrt(diff):G4}, |reference| = {Math.Sqrt(norm):G4}");
                    }
                }
                if (capture)
                {
                    // A capture that failed falls back to eager and would agree trivially.
                    var exec = typeof(CompiledTrainingPlan<float>)
                        .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(concrete);
                    Assert.True(exec is IntPtr handle && handle != IntPtr.Zero,
                        "no graph was captured, so the capture rows compared eager with eager");
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = prior;
            gpu?.Dispose();
        }
    }

    private static double GlobalNorm(double[][] g) => Math.Sqrt(g.Sum(t => t.Sum(v => v * v)));

    private static double GlobalNorm(float[][] g) => Math.Sqrt(g.Sum(t => t.Sum(v => (double)v * v)));

    private static double[][] AddL2(float[][] g, float[][] theta, double l2)
        => g.Select((t, p) => t.Select((v, i) => v + l2 * theta[p][i]).ToArray()).ToArray();

    private static double[][] AddL2(double[][] g, float[][] theta, double l2)
        => g.Select((t, p) => t.Select((v, i) => v + l2 * theta[p][i]).ToArray()).ToArray();

    private static double[][] ClipLikeThePlan(float[][] g, double maxNorm)
        => ClipLikeThePlan(g.Select(t => t.Select(v => (double)v).ToArray()).ToArray(), maxNorm);

    private static double[][] ClipLikeThePlan(double[][] g, double maxNorm)
    {
        double coefficient = Math.Min(1.0, maxNorm / (GlobalNorm(g) + 1e-6));
        return g.Select(t => t.Select(v => v * coefficient).ToArray()).ToArray();
    }

    private static double[][] Subtract(double[][] a, double[][] b)
        => a.Select((t, p) => t.Select((v, i) => v - b[p][i]).ToArray()).ToArray();

    /// <summary>
    /// A training loop recompiles when the batch shape changes (the short last batch of an epoch). The new plan must
    /// continue the optimizer - moments, step count - or Adam restarts from step 1 every epoch. Reference: one Adam
    /// trajectory across both batch sizes.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_plan_for_a_new_batch_shape_continues_the_previous_plans_optimizer(bool onGpu)
    {
        var prior = AiDotNetEngine.Current;
        DirectGpuTensorEngine? gpu = null;
        if (onGpu) Skip.IfNot(TryGpu(out gpu) && gpu is not null, "GPU backend did not resolve.");
        IEngine engine = onGpu ? gpu! : new CpuEngine();
        try
        {
            AiDotNetEngine.Current = engine;
            var parameters = new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]), Rand([Hidden, Outputs], 4, 0.3f), new Tensor<float>([Outputs]) };
            if (onGpu) foreach (var p in parameters) p.Gpu();
            ICompiledTrainingPlan<float> Compile(Tensor<float> x, Tensor<float> y)
            {
                using var scope = GraphMode.EnableTraining(parameters);
                Loss(engine, x, y, parameters, composedMse: true);
                return scope.CompileTraining(parameters);
            }
            var m = parameters.Select(t => new double[t.Length]).ToArray();
            var v = parameters.Select(t => new double[t.Length]).ToArray();
            int t = 0;
            void StepAndCheck(ICompiledTrainingPlan<float> plan, Tensor<float> x, Tensor<float> y, int s)
            {
                FeedBatch(x, y, s);
                var g = CpuTapeGradients(x, y, parameters, composedMse: true);
                t++;
                var expected = new double[parameters.Length][];
                for (int p = 0; p < parameters.Length; p++)
                {
                    var theta = parameters[p].ToArray();
                    expected[p] = new double[theta.Length];
                    for (int i = 0; i < theta.Length; i++)
                    {
                        m[p][i] = 0.9 * m[p][i] + 0.1 * g[p][i];
                        v[p][i] = 0.999 * v[p][i] + 0.001 * g[p][i] * g[p][i];
                        expected[p][i] = theta[i] - 1e-2 * (m[p][i] / (1 - Math.Pow(0.9, t))) / (Math.Sqrt(v[p][i] / (1 - Math.Pow(0.999, t))) + 1e-8);
                    }
                }
                plan.Step();
                for (int p = 0; p < parameters.Length; p++)
                {
                    var w = parameters[p].ToArray();
                    for (int i = 0; i < w.Length; i++)
                        Assert.True(Math.Abs(w[i] - expected[p][i]) <= 1e-4,
                            $"step {t}, param {p}[{i}]: plan weight {w[i]} != reference Adam {expected[p][i]}");
                }
            }

            var xFull = Rand([Batch, Inputs], 1, 1f);
            var yFull = Rand([Batch, Outputs], 2, 1f);
            var xTail = Rand([Batch / 2 + 3, Inputs], 5, 1f);
            var yTail = Rand([Batch / 2 + 3, Outputs], 6, 1f);
            using var full = Compile(xFull, yFull);
            full.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
            for (int s = 0; s < 3; s++) StepAndCheck(full, xFull, yFull, s);

            using var tail = Compile(xTail, yTail);
            tail.ContinueOptimizerFrom(full);
            StepAndCheck(tail, xTail, yTail, 3);

            // And back: the full-batch plan continues from the tail plan's state, not its own stale one. Enough steps
            // for a GPU plan to warm up, capture and replay after the restore.
            full.ContinueOptimizerFrom(tail);
            for (int s = 4; s < 10; s++) StepAndCheck(full, xFull, yFull, s);
            if (onGpu && gpu!.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend
                && Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") != "0")
            {
                var exec = (IntPtr)typeof(CompiledTrainingPlan<float>)
                    .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(full)!;
                Assert.True(exec != IntPtr.Zero, "the restored plan never captured a graph, so the replay path went untested");
            }

            // The plans share one moment store, so a further round trip copies nothing and keeps the captured graph
            // (it covers forward and backward only and never addresses the moments).
            var group = typeof(CompiledTrainingPlan<float>).GetField("_sharedMoments", BindingFlags.NonPublic | BindingFlags.Instance)!;
            Assert.NotNull(group.GetValue(full));
            Assert.Same(group.GetValue(full), group.GetValue(tail));
            var graphField = typeof(CompiledTrainingPlan<float>).GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)!;
            var graphBefore = (IntPtr)graphField.GetValue(full)!;
            tail.ContinueOptimizerFrom(full);
            StepAndCheck(tail, xTail, yTail, 10);
            full.ContinueOptimizerFrom(tail);
            StepAndCheck(full, xFull, yFull, 11);
            Assert.Equal(graphBefore, (IntPtr)graphField.GetValue(full)!);

            // Disposing one member must not free the store the other still steps with.
            tail.ContinueOptimizerFrom(full);
            full.Dispose();
            StepAndCheck(tail, xTail, yTail, 12);
            StepAndCheck(tail, xTail, yTail, 13);
        }
        finally
        {
            AiDotNetEngine.Current = prior;
            gpu?.Dispose();
        }
    }

    /// <summary>
    /// A GC finalizer that releases a dead GPU result queues its device free; the next GPU op drains the queue. When
    /// that op ran inside the step capture, the free was issued on the capturing stream and RECORDED into the graph,
    /// so every launch freed memory the graph did not own. Measured only in the full test suite (a long process full
    /// of dead GPU results): step 4 - the first captured launch - reported a negative or zero mean-squared loss.
    /// Here the free is queued deterministically from inside the capture.
    /// </summary>
    /// <summary>
    /// The capture released its gate, counted its nodes into the LastCapture* properties, then read them back to build
    /// its node counts: another thread's capture in between replaced them, and this graph reported that one's nodes.
    /// The hook runs a second, smaller capture on another thread at exactly that point.
    /// </summary>
    [SkippableFact]
    public void A_capture_reports_its_own_node_counts_when_another_thread_captures_after_it()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        // A worker still capturing when its wait times out must not find the engine and buffers disposed under it: they
        // are disposed only once the worker is known to be done (and the test fails on the hang).
        bool workerHung = false;
        AiDotNet.Tensors.Engines.DirectGpu.IGpuBuffer? a = null, b = null;
        try
        {
            using var op = gpu.EnterGpuOp();
            var maybeCuda = gpu.GetBackend() as AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend;
            Skip.If(maybeCuda is null, "Graph capture is CUDA-only.");
            if (maybeCuda is null) return;
            AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend cuda = maybeCuda;
            var engine = gpu;
            var capture = (AiDotNet.Tensors.Engines.DirectGpu.IGpuGraphCapture)cuda;
            var bufferA = cuda.AllocateBuffer(new float[256]);
            a = bufferA;
            var bufferB = cuda.AllocateBuffer(new float[256]);
            b = bufferB;
            void Large() { for (int k = 0; k < 4; k++) cuda.Scale(bufferA, bufferB, 1.5f, 256); }
            void Small() => cuda.Scale(bufferB, bufferA, 0.5f, 256);

            // The two reference captures establish that this device captures at all (a skip otherwise); the
            // instrumented capture is the operation under test, so its failure fails the test.
            int Kernels(Action body, bool instrumented)
            {
                var graph = cuda.CaptureGraph(body);
                if (instrumented)
                    Assert.True(graph != IntPtr.Zero, "the instrumented capture failed: " + capture.LastCaptureFailure);
                else
                    Skip.If(graph == IntPtr.Zero, "capture failed: " + capture.LastCaptureFailure);
                int kernels = capture.LastCaptureNodeCounts?.Kernel ?? -1;
                cuda.DestroyCapturedGraph(graph);
                return kernels;
            }
            int largeAlone = Kernels(Large, instrumented: false), smallAlone = Kernels(Small, instrumented: false);
            Assert.NotEqual(largeAlone, smallAlone);   // otherwise the overwrite could not show

            int otherThreadCaptures = 0;
            Exception? otherFailure = null;
            int testThread = Environment.CurrentManagedThreadId;
            AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.TestHookAfterCaptureCounted = () =>
            {
                // Only this test's capture: the hook is process-wide, and the other thread's capture runs it too.
                if (Environment.CurrentManagedThreadId != testThread) return;
                if (Interlocked.Exchange(ref otherThreadCaptures, 1) != 0) return;
                var other = new Thread(() =>
                {
                    try
                    {
                        using var otherOp = engine.EnterGpuOp();
                        var graph = cuda.CaptureGraph(Small);
                        if (graph != IntPtr.Zero) cuda.DestroyCapturedGraph(graph);
                    }
                    catch (Exception ex) { otherFailure = ex; }
                }) { IsBackground = true };   // a hung worker must not keep the test process alive
                other.Start();
                if (!other.Join(TimeSpan.FromSeconds(60)))
                {
                    workerHung = true;
                    otherFailure = new TimeoutException("the other capture hung");
                }
            };
            int reported;
            try { reported = Kernels(Large, instrumented: true); }
            finally { AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.TestHookAfterCaptureCounted = null; }

            Assert.False(workerHung, "the other thread's capture never finished");
            Assert.Null(otherFailure);
            Assert.Equal(1, otherThreadCaptures);
            Assert.Equal(smallAlone, cuda.LastCaptureKernelNodeCount);   // the other capture did overwrite the telemetry
            Assert.Equal(largeAlone, reported);
        }
        finally
        {
            if (!workerHung)
            {
                a?.Dispose();
                b?.Dispose();
                gpu.Dispose();
            }
        }
    }

    [SkippableFact]
    public void A_finalizer_free_queued_during_capture_is_not_recorded_into_the_step_graph()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            var cuda = (AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend)gpu.GetBackend()!;

            var eager = Train(gpu, capture: false);
            var clean = Train(gpu, capture: true);
            int cleanFreeNodes = cuda.LastCaptureFreeNodeCount;
            Assert.True(clean.ReplayedAGraph, "the reference plan is not replaying a graph after warm-up");
            int queued = 0;
            AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.TestHookInsideCapture = () =>
            {
                // A pre-capture allocation, released as its finalizer would: pointer claimed, free queued.
                var victim = cuda.AllocateBuffer(4096);
                var ptrField = victim.GetType().GetField("_devicePtr", BindingFlags.NonPublic | BindingFlags.Instance)!;
                var ctxField = victim.GetType().GetField("_context", BindingFlags.NonPublic | BindingFlags.Instance)!;
                var streamField = victim.GetType().GetField("_asyncFreeStream", BindingFlags.NonPublic | BindingFlags.Instance)!;
                var ptr = (IntPtr)ptrField.GetValue(victim)!;
                var ctx = (IntPtr)ctxField.GetValue(victim)!;
                var stream = (IntPtr)streamField.GetValue(victim)!;
                var gen = (long)victim.GetType().GetField("_contextGeneration", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(victim)!;
                ptrField.SetValue(victim, IntPtr.Zero);
                GC.SuppressFinalize(victim);
                AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.PendingFinalizerFrees.Enqueue((ptr, ctx, gen, stream));
                queued++;
            };
            Run captured;
            try { captured = Train(gpu, capture: true); }
            finally { AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.TestHookInsideCapture = null; }

            Assert.True(queued > 0, "the capture never opened, so nothing was tested");
            Assert.Equal(cleanFreeNodes, cuda.LastCaptureFreeNodeCount);
            Assert.True(captured.ReplayedAGraph, "the plan is not replaying a graph after warm-up");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6} (captured {captured.StepStates[s]}, eager {eager.StepStates[s]})");
        }
    }

    /// <summary>
    /// The backend's compute stream is shared by every thread using the engine, and a stream capture records whatever
    /// is enqueued on the stream. When the step captured on that stream, another thread's op landed IN the step graph
    /// (replayed every step, never run for its own thread) or invalidated the capture. Measured in the full suite:
    /// captured losses of 0 and -176, and dozens of unrelated tests failing "cuEventQuery failed: Invalid value".
    /// Here a second thread runs an op on the same engine from inside the capture and waits for its result.
    /// </summary>
    [SkippableFact]
    public void Another_threads_op_during_a_step_capture_runs_for_that_thread_and_stays_out_of_the_graph()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        using (gpu)
        {
            AiDotNetEngine.Current = gpu;
            Skip.IfNot(gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
                "Whole-step graph capture is CUDA-only.");
            Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
                "Graph capture is disabled for this process.");
            var cuda = (AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend)gpu.GetBackend()!;

            var eager = Train(gpu, capture: false);
            var clean = Train(gpu, capture: true);
            int cleanKernels = cuda.LastCaptureKernelNodeCount;
            Assert.True(clean.ReplayedAGraph, "the reference plan is not replaying a graph after warm-up");

            var a = Rand([256], 11, 1f);
            var b = Rand([256], 12, 1f);
            float[]? foreignResult = null;
            Exception? foreignError = null;
            AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.TestHookInsideCapture = () =>
            {
                var other = new System.Threading.Thread(() =>
                {
                    try { foreignResult = gpu.TensorAdd(a, b).ToArray(); }
                    catch (Exception ex) { foreignError = ex; }
                });
                other.Start();
                other.Join();
            };
            Run captured;
            try { captured = Train(gpu, capture: true); }
            finally { AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.TestHookInsideCapture = null; }

            Assert.Null(foreignError);
            Assert.NotNull(foreignResult);
            var av = a.ToArray(); var bv = b.ToArray();
            for (int i = 0; i < av.Length; i++)
                Assert.True(Math.Abs(foreignResult![i] - (av[i] + bv[i])) <= 1e-5f, $"foreign op element {i} is wrong");
            Assert.Equal(cleanKernels, cuda.LastCaptureKernelNodeCount);
            Assert.True(captured.ReplayedAGraph, "the plan is not replaying a graph after warm-up");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(eager.Losses[s] - captured.Losses[s]) <= 1e-5 * Math.Max(1, Math.Abs(eager.Losses[s])),
                    $"step {s}: captured loss {captured.Losses[s]:G6} != eager {eager.Losses[s]:G6} (captured {captured.StepStates[s]}, eager {eager.StepStates[s]})");
        }
    }

    private static Tensor<float> Loss(IEngine e, Tensor<float> x, Tensor<float> y, Tensor<float>[] w, bool composedMse,
        FusedActivationType hidden = FusedActivationType.ReLU)
    {
        var h = e.FusedLinear(x, w[0], w[1], hidden);
        var pred = e.FusedLinear(h, w[2], w[3], FusedActivationType.None);
        if (!composedMse) return e.TensorMSELoss(pred, y);
        var diff = e.TensorSubtract(pred, y);
        return e.ReduceMean(e.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
    }

    /// <summary>
    /// A compiled plan can outlive the engine it captured its step graph on - AiDotNet caches the compiled training
    /// step per thread and disposes it on the next model's setup, after the previous model's engine is gone.
    /// Disposing it then threw "cuStreamSynchronize (graph destroy) failed: Invalid context" (measured in the
    /// AiDotNet model-family suite). The dead context already reclaimed the graph; disposal must just let go.
    /// </summary>
    [SkippableFact]
    public void A_plan_whose_engine_was_disposed_disposes_without_touching_the_dead_context()
    {
        Skip.IfNot(TryGpu(out var gpu) && gpu is not null, "GPU backend did not resolve.");
        Skip.IfNot(gpu!.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend,
            "Whole-step graph capture is CUDA-only.");
        Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_CUDA_GRAPH_STEP") == "0",
            "Graph capture is disabled for this process.");
        AiDotNetEngine.Current = gpu;
        var x = Rand([Batch, Inputs], 1, 1f);
        var y = Rand([Batch, Outputs], 2, 1f);
        var parameters = new[] { Rand([Inputs, Hidden], 3, 0.3f), new Tensor<float>([Hidden]), Rand([Hidden, Outputs], 4, 0.3f), new Tensor<float>([Outputs]) };
        foreach (var p in parameters) p.Gpu();
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            Loss(gpu, x, y, parameters, composedMse: false);
            plan = scope.CompileTraining(parameters);
        }
        plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 1e-2f);
        for (int s = 0; s < 6; s++) { FeedBatch(x, y, s); plan.Step(); }
        var exec = (IntPtr)typeof(CompiledTrainingPlan<float>)
            .GetField("_stepGraphExec", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(plan)!;
        Assert.True(exec != IntPtr.Zero, "no graph was captured, so the dead-context disposal went untested");

        AiDotNetEngine.Current = _prior;
        gpu.Dispose();
        plan.Dispose();
    }

    private static double CpuLoss(Tensor<float> x, Tensor<float> y, Tensor<float>[] parameters, bool composedMse)
    {
        var prior = AiDotNetEngine.Current;
        var cpu = new CpuEngine();
        try
        {
            AiDotNetEngine.Current = cpu;
            Tensor<float> Copy(Tensor<float> t) => new Tensor<float>(t.ToArray(), t.Shape.ToArray());
            return Loss(cpu, Copy(x), Copy(y), parameters.Select(Copy).ToArray(), composedMse).ToArray()[0];
        }
        finally { AiDotNetEngine.Current = prior; }
    }

    private static float[][] CpuTapeGradients(Tensor<float> x, Tensor<float> y, Tensor<float>[] parameters, bool composedMse,
        FusedActivationType hidden = FusedActivationType.ReLU)
    {
        var prior = AiDotNetEngine.Current;
        var cpu = new CpuEngine();
        try
        {
            AiDotNetEngine.Current = cpu;
            Tensor<float> Copy(Tensor<float> t) => new Tensor<float>(t.ToArray(), t.Shape.ToArray());
            var w = parameters.Select(Copy).ToArray();
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<float>();
            var loss = Loss(cpu, Copy(x), Copy(y), w, composedMse, hidden);
            var grads = tape.ComputeGradients(loss, w);
            return w.Select(p => grads[p].ToArray()).ToArray();
        }
        finally { AiDotNetEngine.Current = prior; }
    }

    private static float[][] CpuTapeGradients(Tensor<float> x, Tensor<float> y, Tensor<float>[] parameters,
        Func<IEngine, Tensor<float>, Tensor<float>, Tensor<float>[], Tensor<float>> loss)
    {
        var prior = AiDotNetEngine.Current;
        var cpu = new CpuEngine();
        try
        {
            AiDotNetEngine.Current = cpu;
            Tensor<float> Copy(Tensor<float> t) => new Tensor<float>(t.ToArray(), t.Shape.ToArray());
            var w = parameters.Select(Copy).ToArray();
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<float>();
            var grads = tape.ComputeGradients(loss(cpu, Copy(x), Copy(y), w), w);
            return w.Select(p => grads[p].ToArray()).ToArray();
        }
        finally { AiDotNetEngine.Current = prior; }
    }
}
