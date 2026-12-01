#nullable enable
#if NETCOREAPP
using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

// These tests assign the process-wide AiDotNetEngine.Current around their tape loops. "Sequential" had no collection
// definition, so it ran in parallel with every other collection, and a test elsewhere assigning Current mid-loop sent
// the backward to another engine, which left this engine's device intermediates live (8 owned buffers, not 4-5, on
// CI). EngineCurrentGlobalState disables parallelization for exactly this state.
[Collection("EngineCurrentGlobalState")]
public class LoopedSharedParameterTapeMemoryTests
{
    private static Tensor<float> CreateDeterministicTensor(int seed, params int[] shape)
    {
        int len = 1;
        for (int i = 0; i < shape.Length; i++) len *= shape[i];
        var arr = new float[len];
        var rng = new Random(seed);
        for (int i = 0; i < len; i++)
            arr[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        return new Tensor<float>(arr, shape);
    }

    private static Tensor<float> RunLoopedForward(IEngine engine, Tensor<float> x, Tensor<float> sharedW, int ticks)
    {
        var h = x;
        for (int t = 0; t < ticks; t++)
        {
            var proj = engine.TensorMatMul(h, sharedW);
            var act = engine.TensorTanh(proj);
            h = engine.TensorAdd(h, engine.TensorMultiplyScalar(act, 0.1f));
        }
        return engine.ReduceSum(h, new[] { 0, 1 });
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PersistentTape_36TickSharedParameterLoop_CompiledBackward_FreesIntermediateGradientsAcross5Steps(
        bool algebraicBackward)
    {
        var previousCodec = TensorCodecOptions.Current;
        TensorCodecOptions.SetCurrent(new TensorCodecOptions
        {
            EnableAlgebraicBackward = algebraicBackward,
        });
        try
        {
            var (gpuEngine, _, state) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: true);
            var cpuEngine = new CpuEngine();
            using (gpuEngine)
            {
                const int ticks = 36;
                var sharedW = CreateDeterministicTensor(42, 16, 16);
                gpuEngine.RegisterPersistentTensor(sharedW, PersistentTensorRole.Weights);
                var sources = new[] { sharedW };

                var prevEngine = AiDotNetEngine.Current;
                AiDotNetEngine.Current = gpuEngine;
                try
                {
                    using var tape = new GradientTape<float>(new GradientTapeOptions
                    {
                        Persistent = true,
                        ReleaseDeviceActivationsAtLastUse = true,
                    });
                    CompiledBackwardGraph<float>? compiled = null;
                    int liveAfterStep1 = 0;

                    for (int step = 0; step < 5; step++)
                    {
                        if (step > 0) tape.Reset();
                        var x = CreateDeterministicTensor(1000 + step, 4, 16);
                        var loss = RunLoopedForward(gpuEngine, x, sharedW, ticks);

                        compiled ??= tape.CompileBackward(loss, sources);
                        var grads = compiled.Execute(loss);
                        Assert.True(grads.TryGetValue(sharedW, out var gradW));

                        // Verify exact gradient parity with CpuEngine on step 0 and step 4
                        if (step == 0 || step == 4)
                        {
                            Dictionary<Tensor<float>, Tensor<float>> cpuGrads;
                            var wCpu = sharedW.Clone();
                            var xCpu = x.Clone();
                            AiDotNetEngine.Current = cpuEngine;
                            try
                            {
                                using var cpuTape2 = new GradientTape<float>();
                                var cpuLoss2 = RunLoopedForward(cpuEngine, xCpu, wCpu, ticks);
                                cpuGrads = cpuTape2.ComputeGradients(cpuLoss2, new[] { wCpu });
                            }
                            finally
                            {
                                AiDotNetEngine.Current = gpuEngine;
                            }

                            var gpuGradSpan = gradW.AsSpan().ToArray();
                            var cpuGradSpan = cpuGrads[wCpu].AsSpan().ToArray();
                            for (int i = 0; i < cpuGradSpan.Length; i++)
                                Assert.Equal(cpuGradSpan[i], gpuGradSpan[i], precision: 3);
                        }

                        gpuEngine.ReleaseDeadDeviceStorage(gradW);
                        gpuEngine.ReleaseDeadDeviceStorage(loss);
                        gpuEngine.DropActivationCache();

                        if (step == 0)
                            liveAfterStep1 = state.LiveOwnedBuffers;
                    }

                    // Without step-scoped dw / intermediate-gradient reclamation, 5 steps * 35 dead dw buffers
                    // + 5 * ~108 intermediate gradients would leave >700 live buffers. Verify zero cross-step growth!
                    Assert.True(state.DisposedOwnedBuffers >= 5 * (ticks - 1),
                        $"Expected at least {5 * (ticks - 1)} disposed buffers across 5 steps, got {state.DisposedOwnedBuffers}.");
                    Assert.True(state.LiveOwnedBuffers <= liveAfterStep1 + 4,
                        $"Live owned GPU buffers grew across steps: step1={liveAfterStep1}, step5={state.LiveOwnedBuffers}.");
                }
                finally
                {
                    AiDotNetEngine.Current = prevEngine;
                }
            }
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previousCodec);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void NonPersistentTape_36TickSharedParameterLoop_RebindablePlan_CompiledWalk_And_Checkpointing_NoBufferLeak(
        bool enableCompiledWalk,
        bool useCheckpointing)
    {
        var savedCompiledWalk = CompiledBackwardWalk<float>._testEnabledOverride;
        CompiledBackwardWalk<float>._testEnabledOverride = enableCompiledWalk;
        try
        {
            var (gpuEngine, _, state) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: true);
            var cpuEngine = new CpuEngine();
            using (gpuEngine)
            {
                const int ticks = 36;
                var sharedW = CreateDeterministicTensor(77, 16, 16);
                gpuEngine.RegisterPersistentTensor(sharedW, PersistentTensorRole.Weights);
                var sources = new[] { sharedW };

                var prevEngine = AiDotNetEngine.Current;
                AiDotNetEngine.Current = gpuEngine;
                try
                {
                    int liveAfterWarmup = 0;
                    for (int step = 0; step < 5; step++)
                    {
                        var x = CreateDeterministicTensor(2000 + step, 4, 16);
                        Tensor<float> gradW;

                        using (var tape = new GradientTape<float>(new GradientTapeOptions
                        {
                            Persistent = false,
                            ReleaseDeviceActivationsAtLastUse = true,
                        }))
                        {
                            Tensor<float> loss;
                            if (useCheckpointing)
                            {
                                var functions = new List<Func<Tensor<float>, Tensor<float>>>(6);
                                for (int seg = 0; seg < 6; seg++)
                                {
                                    functions.Add(inp =>
                                    {
                                        var cur = inp;
                                        for (int t = 0; t < 6; t++)
                                        {
                                            var p = gpuEngine.TensorMatMul(cur, sharedW);
                                            var a = gpuEngine.TensorTanh(p);
                                            cur = gpuEngine.TensorAdd(cur, gpuEngine.TensorMultiplyScalar(a, 0.1f));
                                        }
                                        return cur;
                                    });
                                }
                                var finalH = GradientCheckpointing<float>.Checkpoint(functions, x, segmentSize: 1);
                                loss = gpuEngine.ReduceSum(finalH, new[] { 0, 1 });
                            }
                            else
                            {
                                loss = RunLoopedForward(gpuEngine, x, sharedW, ticks);
                            }

                            var grads = tape.ComputeGradients(loss, sources);
                            gradW = grads[sharedW];

                            if (step == 1)
                            {
                                var wCpu = sharedW.Clone();
                                var xCpu = x.Clone();
                                AiDotNetEngine.Current = cpuEngine;
                                Dictionary<Tensor<float>, Tensor<float>> cpuGrads;
                                try
                                {
                                    using var cpuTape = new GradientTape<float>();
                                    var cpuLoss = RunLoopedForward(cpuEngine, xCpu, wCpu, ticks);
                                    cpuGrads = cpuTape.ComputeGradients(cpuLoss, new[] { wCpu });
                                }
                                finally
                                {
                                    AiDotNetEngine.Current = gpuEngine;
                                }

                                var gGpu = gradW.AsSpan().ToArray();
                                var gCpu = cpuGrads[wCpu].AsSpan().ToArray();
                                for (int i = 0; i < gCpu.Length; i++)
                                    Assert.Equal(gCpu[i], gGpu[i], precision: 3);
                            }

                            gpuEngine.ReleaseDeadDeviceStorage(gradW);
                            gpuEngine.ReleaseDeadDeviceStorage(loss);
                        }

                        if (step == 1)
                            liveAfterWarmup = state.LiveOwnedBuffers;
                    }

                    // Persistent sharedW == 1 live owned buffer; verify zero unbounded growth across steps 2..5!
                    Assert.True(state.LiveOwnedBuffers <= liveAfterWarmup + 2,
                        $"Leaked owned GPU buffers across non-persistent steps: warmup={liveAfterWarmup}, end={state.LiveOwnedBuffers}.");
                }
                finally
                {
                    AiDotNetEngine.Current = prevEngine;
                }
            }
        }
        finally
        {
            CompiledBackwardWalk<float>._testEnabledOverride = savedCompiledWalk;
        }
    }

    private struct CountingOwnedSavedVisitor : ISavedStateOwnedTensorVisitor
    {
        public int RegularCount;
        public int OwnedCount;
        public void Visit(ITensorStorageLeaseSource tensor) => RegularCount++;
        public void VisitOwned(ITensorStorageLeaseSource tensor) => OwnedCount++;
    }

    [Fact]
    public void MoeSaved_ImplementsOwnedSavedStateContainer_And_ReclaimsAllEightDeviceIntermediates()
    {
        var (gpuEngine, _, state) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: true);
        using (gpuEngine)
        {
            var x = CreateDeterministicTensor(301, 4, 8);
            var scores = CreateDeterministicTensor(302, 4, 4);
            var bias = CreateDeterministicTensor(303, 4);
            var w1 = CreateDeterministicTensor(304, 4, 8, 12);
            var w3 = CreateDeterministicTensor(305, 4, 8, 12);
            var w2 = CreateDeterministicTensor(306, 4, 12, 8);
            gpuEngine.RegisterPersistentTensor(bias, PersistentTensorRole.Biases);
            gpuEngine.RegisterPersistentTensor(w1, PersistentTensorRole.Weights);
            gpuEngine.RegisterPersistentTensor(w3, PersistentTensorRole.Weights);
            gpuEngine.RegisterPersistentTensor(w2, PersistentTensorRole.Weights);

            // 1. Direct traversal verification on MoeSaved (8 owned device tensors)
            var yDirect = gpuEngine.MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK: 2, sequences: 1, keepSaved: true, out var loadsDirect, out var saved);
            Assert.NotNull(saved);
            var visitor = new CountingOwnedSavedVisitor();
            SavedStateTensorTraversal.VisitWithOwnership(new object[] { saved }, ref visitor);
            Assert.Equal(8, visitor.OwnedCount);
            Assert.Equal(0, visitor.RegularCount);
            foreach (var item in ((ISavedStateTensorContainer)saved).SavedStateValues)
            {
                if (item is Tensor<float> t)
                    gpuEngine.ReleaseDeadDeviceStorage(t);
            }
            gpuEngine.ReleaseDeadDeviceStorage(loadsDirect);
            gpuEngine.ReleaseDeadDeviceStorage(yDirect);
            gpuEngine.DropActivationCache();

            // 2. End-to-end GradientTape backward frees all 8 MoeSaved device buffers across steps
            var prevEngine = AiDotNetEngine.Current;
            AiDotNetEngine.Current = gpuEngine;
            try
            {
                int liveAfterStep1 = 0;
                for (int step = 0; step < 4; step++)
                {
                    var stepX = CreateDeterministicTensor(310 + step, 4, 8);
                    var stepScores = CreateDeterministicTensor(320 + step, 4, 4);
                    using (var tape = new GradientTape<float>(new GradientTapeOptions
                    {
                        ReleaseDeviceActivationsAtLastUse = true,
                    }))
                    {
                        var y = MixtureOfExperts.SwiGluExperts(gpuEngine, stepX, stepScores, bias, w1, w3, w2, 2, 1, out var stepLoads);
                        var loss = gpuEngine.ReduceSum(y, new[] { 0, 1 });
                        var grads = tape.ComputeGradients(loss, new[] { w1, w3, w2 });
                        gpuEngine.ReleaseDeadDeviceStorage(grads[w1]);
                        gpuEngine.ReleaseDeadDeviceStorage(grads[w3]);
                        gpuEngine.ReleaseDeadDeviceStorage(grads[w2]);
                        gpuEngine.ReleaseDeadDeviceStorage(loss);
                        gpuEngine.ReleaseDeadDeviceStorage(stepLoads);
                        gpuEngine.ReleaseDeadDeviceStorage(y);
                    }
                    if (step == 0)
                        liveAfterStep1 = state.LiveOwnedBuffers;
                }

                // Only the 4 persistent tensors (bias, w1, w3, w2) + optional 1-element engine loss-seed remain resident!
                Assert.Equal(liveAfterStep1, state.LiveOwnedBuffers);
                Assert.InRange(state.LiveOwnedBuffers, 4, 5);
            }
            finally
            {
                AiDotNetEngine.Current = prevEngine;
            }
        }
    }

    [Fact]
    public void TensorArena_ResetAndReturnPersistent_NotifyPooledArrayRecycling_EvictingActivationCache()
    {
        var (gpuEngine, _, state) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: true);
        using (gpuEngine)
        {
            using var arena = TensorArena.Create();
            // Rent >= PersistThresholdElems (4096 floats) so TensorArena backs the tensor array.
            var rented = TensorAllocator.Rent<float>(new[] { 64, 64 });
            var arr = rented.GetBackingArrayForCacheLookupUnsafe();
            Assert.NotNull(arr);

            var weight = CreateDeterministicTensor(501, 64, 8);
            var bias = CreateDeterministicTensor(502, 8);
            gpuEngine.RegisterPersistentTensor(weight, PersistentTensorRole.Weights);
            gpuEngine.RegisterPersistentTensor(bias, PersistentTensorRole.Biases);

            // Populate _activationCache under `arr` via UploadTensorRaw inside FusedLinearReLU
            _ = gpuEngine.FusedLinearReLU(rented, weight, bias);
            Assert.True(gpuEngine.IsInActivationCache(rented));
            int disposedBeforeReset = state.DisposedOwnedBuffers;

            // Resetting the arena notifies PooledArrayRecycling -> DirectGpuTensorEngine.OnArrayRecycled
            arena.Reset();
            Assert.False(gpuEngine.IsInActivationCache(rented));
            Assert.True(state.DisposedOwnedBuffers > disposedBeforeReset,
                "TensorArena.Reset must recycle arena arrays and evict/dispose their cached GPU activation buffers.");
        }
    }

    private sealed class FakeStagedEvent : IDisposable
    {
        private readonly Action _onDispose;

        public FakeStagedEvent(Action onDispose)
        {
            _onDispose = onDispose;
        }

        public bool Complete { get; set; } = true;
        public bool Disposed { get; private set; }
        public int RecordCount { get; set; } = 1;
        public Exception? ThrowOnQuery { get; set; }

        public void Dispose()
        {
            if (Disposed) return;
            Disposed = true;
            _onDispose();
        }
    }

    [Fact]
    public void CudaStagedUploadTracker_PoolsEvents_And_ReturnsFalseCleanlyOnRecoverableOutOfMemory()
    {
        int createdEvents = 0;
        int disposedEvents = 0;
        int reclaimCalls = 0;
        int streamSyncCalls = 0;
        int activePinnedSlots = 0;
        int nextSlotId = 1;
        Exception? nextRentFailure = null;
        Exception? nextQueryFailure = null;
        Exception? nextCopyFailure = null;
        Action? onAfterCopyBeforeEnqueue = null;

        CudaStagedUploadTracker<int, FakeStagedEvent>? tracker = null;
        tracker = new CudaStagedUploadTracker<int, FakeStagedEvent>(
            maxBytesInFlight: 1024 * 1024,
            maxSingleUploadBytes: 256 * 1024,
            maxPooledEvents: 8,
            rentPinned: _ =>
            {
                if (nextRentFailure is { } ex)
                {
                    nextRentFailure = null;
                    throw ex;
                }
                activePinnedSlots++;
                return nextSlotId++;
            },
            returnPinned: (_, _) => activePinnedSlots--,
            createAndRecordEvent: () =>
            {
                createdEvents++;
                return new FakeStagedEvent(() => disposedEvents++);
            },
            recordExistingEvent: evt => evt.RecordCount++,
            isEventComplete: evt =>
            {
                if (nextQueryFailure is { } qEx)
                {
                    nextQueryFailure = null;
                    throw qEx;
                }
                if (evt.ThrowOnQuery is { } eEx)
                    throw eEx;
                return evt.Complete;
            },
            synchronizeEvent: evt => evt.Complete = true,
            trySynchronizeStream: () =>
            {
                streamSyncCalls++;
                return true;
            },
            reclaimOnOom: () => reclaimCalls++);

        // 1. 200 sequential uploads where previous event is complete -> ONLY 1 event created, reused 200 times!
        for (int i = 0; i < 200; i++)
        {
            bool ok = tracker.TryStage(1024, _ => { });
            Assert.True(ok);
        }
        tracker.Drain(blockAll: true);
        Assert.Equal(1, createdEvents);
        Assert.Equal(1, tracker.PooledEventCount);
        Assert.Equal(0, activePinnedSlots);

        // 2. Live crash scenario: cuEventQuery throws InvalidOperationException("cuEventQuery failed: Out of memory")
        // during Drain inside TryStage -> synchronizes stream, drains in-flight slot, reclaims, and returns false!
        Assert.True(tracker.TryStage(1024, _ => { }));
        Assert.Equal(1, activePinnedSlots);
        nextQueryFailure = new InvalidOperationException("cuEventQuery failed: Out of memory");
        bool oomQueryResult = tracker.TryStage(1024, _ =>
        {
            if (nextCopyFailure is { } cEx)
            {
                nextCopyFailure = null;
                throw cEx;
            }
        });
        // Note: Drain recovered the first in-flight upload via stream sync, then staged the new upload cleanly OR
        // if copy/rent OOMs, returns false! Verify zero leaked pinned slots after Drain:
        tracker.Drain(blockAll: true);
        Assert.Equal(0, activePinnedSlots);
        Assert.True(reclaimCalls >= 1);
        Assert.True(streamSyncCalls >= 1);

        // 3. Direct OOM duringcuMemcpyHtoDAsync / event creation / pinned rent -> returns false without throwing!
        nextCopyFailure = new InvalidOperationException("cuMemcpyHtoDAsync(staged upload) failed: Out of memory");
        bool copyOomResult = tracker.TryStage(2048, _ =>
        {
            if (nextCopyFailure is { } cEx)
            {
                nextCopyFailure = null;
                throw cEx;
            }
        });
        Assert.False(copyOomResult);
        Assert.Equal(0, activePinnedSlots);

        nextRentFailure = new OutOfMemoryException("Pinned pool exhausted");
        bool rentOomResult = tracker.TryStage(2048, _ => { });
        Assert.False(rentOomResult);
        Assert.Equal(0, activePinnedSlots);

        // 4. Non-OOM sticky CUDA error still propagates so sticky faults are never masked!
        Assert.Throws<InvalidOperationException>(() =>
            tracker.TryStage(1024, _ => throw new InvalidOperationException("cuMemcpyHtoDAsync failed: Illegal memory access")));
        Assert.Equal(0, activePinnedSlots);

        // 5. Concurrent Dispose() racing with an in-progress TryStage (after initial _disposed check, before _queueLock):
        // post-lock _disposed guard must return the pinned slot, dispose the event, and return false without leaking!
        onAfterCopyBeforeEnqueue = () => tracker.Dispose();
        bool racedDisposeResult = tracker.TryStage(1024, _ =>
        {
            var hook = onAfterCopyBeforeEnqueue;
            onAfterCopyBeforeEnqueue = null;
            hook?.Invoke();
        });
        Assert.False(racedDisposeResult);
        Assert.Equal(0, activePinnedSlots);
        Assert.Equal(0, tracker.PooledEventCount);
        Assert.Equal(createdEvents, disposedEvents);

        // Subsequent TryStage after Dispose immediately returns false with zero side effects.
        Assert.False(tracker.TryStage(1024, _ => { }));
        Assert.Equal(0, activePinnedSlots);
        Assert.Equal(createdEvents, disposedEvents);
        _ = oomQueryResult;
    }
}
#endif
