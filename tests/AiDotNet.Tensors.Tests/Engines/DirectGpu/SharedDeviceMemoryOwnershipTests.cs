// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// One CUDA connection serves many engines in turn, as a server that loads and unloads models does. What an engine
/// allocated goes when the engine is disposed, without a garbage collection, and what the connection keeps for itself
/// does not depend on how many threads used it.
/// </summary>
[Collection("DirectGpuSerial")]
public class SharedDeviceMemoryOwnershipTests
{
    private static Tensor<float> Filled(int rows, int columns, int seed)
    {
        var rng = new Random(seed);
        var data = new float[rows * columns];
        for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() - 0.5);
        return new Tensor<float>(data, new[] { rows, columns });
    }

    private static CudaBackend OpenDevice()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "Needs CUDA.");
        var backend = new CudaBackend();
        if (!backend.IsAvailable) backend.Dispose();
        Skip.IfNot(backend.IsAvailable, "Needs CUDA.");
        return backend;
    }

    private static void OnNewThread(Action body)
    {
        Exception? failure = null;
        var thread = new Thread(() =>
        {
            try { body(); }
            catch (Exception ex) { failure = ex; }
        });
        thread.Start();
        thread.Join();
        if (failure is not null) throw new InvalidOperationException("The worker thread failed.", failure);
    }

    [SkippableFact]
    public void Disposed_engines_leave_nothing_on_a_shared_device()
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        var account = ((IDeviceMemoryAccounted)backend).MemoryAccount;
        var levels = new List<long>();
        var kept = new List<(Tensor<float> Result, float[] Expected)>();
        var cpu = new CpuEngine();
        for (int i = 0; i < 6; i++)
        {
            var a = Filled(24, 32, i);
            var b = Filled(32, 16, 100 + i);
            using (var engine = new DirectGpuTensorEngine(device))
            using (AiDotNetEngine.UseInCurrentContext(engine))
            {
                IEngine ops = engine;
                // Intermediates nobody disposes, and one result that outlives the engine unread.
                var product = ops.TensorMatMul(a, b);
                var result = ops.TensorAdd(ops.TensorMultiply(product, product), product);
                kept.Add((result, cpu.TensorAdd(cpu.TensorMultiply(cpu.TensorMatMul(a, b), cpu.TensorMatMul(a, b)), cpu.TensorMatMul(a, b)).ToArray()));
            }
            levels.Add(account.AllocatedBytes);
        }

        Assert.All(levels, level => Assert.True(level == levels[0], string.Join(", ", levels)));
        foreach (var (result, expected) in kept)
        {
            var actual = result.ToArray();
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 4);
        }
    }

    // A trained plan holds step scratch, pooled gradients, optimizer state and the upload staging of its input.
    [SkippableFact]
    public void Disposed_training_plans_leave_nothing_on_a_shared_device()
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        var account = ((IDeviceMemoryAccounted)backend).MemoryAccount;
        var levels = new List<long>();
        for (int i = 0; i < 6; i++)
        {
            using (var engine = new DirectGpuTensorEngine(device))
            using (AiDotNetEngine.UseInCurrentContext(engine))
            {
                IEngine ops = engine;
                var w = Filled(32, 16, 1);
                var x = Filled(8, 32, 2);
                var parameters = new[] { w };
                CompiledTrainingPlan<float> plan;
                using (var scope = GraphMode.EnableTraining(parameters))
                {
                    var y = ops.TensorMatMul(x, w);
                    plan = (CompiledTrainingPlan<float>)scope.CompileTraining(parameters, ops.ReduceSum(ops.TensorMultiply(y, y), null));
                }
                using (plan)
                {
                    plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 0.01f);
                    float first = plan.Step().ToArray()[0], last = first;
                    for (int step = 0; step < 6; step++) last = plan.Step().ToArray()[0];
                    Assert.True(last < first, $"The loss went from {first} to {last}.");
                }
            }
            levels.Add(account.AllocatedBytes);
        }

        // The first plan also sets up what the connection keeps for itself.
        Assert.All(levels.GetRange(1, levels.Count - 1), level => Assert.True(level == levels[1], string.Join(", ", levels)));
        Assert.Equal(0, backend.OverlappedUploadTargetsForTests);
    }

    // An async training loop resumes on whichever pool thread finishes its await: each one used to add a workspace.
    [SkippableFact]
    public void Threads_that_take_turns_share_one_cublas_workspace()
    {
        using var backend = OpenDevice();
        Skip.IfNot(backend.IsCublasAvailable, "Needs cuBLAS.");
        using var device = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(device);
        var a = Filled(96, 128, 1);
        var b = Filled(128, 64, 2);
        float[]? expected = null;
        for (int i = 0; i < 5; i++)
        {
            OnNewThread(() =>
            {
                using var product = ((IEngine)engine).TensorMatMul(a, b);
                expected ??= product.ToArray();
                Assert.Equal(expected, product.ToArray());
            });
        }

        var (total, idle) = backend.CublasScratchCountsForTests;
        Assert.Equal(1, total);
        Assert.Equal(1, idle);
    }

    // A handle left attached to the workspace it used last would write where another thread's product now works.
    [SkippableFact]
    public void A_handle_without_scratch_is_detached_from_the_workspace_it_gave_back()
    {
        using var backend = OpenDevice();
        Skip.IfNot(backend.IsCublasAvailable, "Needs cuBLAS.");
        using var device = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(device);
        using (engine.EnterGpuOp()) Assert.Equal((true, true), backend.CublasBindingForTests);

        using var borrowed = new ManualResetEventSlim();
        using var finish = new ManualResetEventSlim();
        (bool, bool) other = default;
        var thread = new Thread(() =>
        {
            using (engine.EnterGpuOp())
            {
                other = backend.CublasBindingForTests;   // takes the workspace this test's thread gave back
                borrowed.Set();
                finish.Wait();
            }
        });
        thread.Start();
        borrowed.Wait();
        bool workspaces = CudaBackendOptions.CublasWorkspace;
        try
        {
            CudaBackendOptions.CublasWorkspace = false;   // no second one, as when the device is out of memory
            using (engine.EnterGpuOp()) Assert.Equal((false, false), backend.CublasBindingForTests);
        }
        finally
        {
            CudaBackendOptions.CublasWorkspace = workspaces;
            finish.Set();
            thread.Join();
        }
        Assert.Equal((true, true), other);
        Assert.Equal(1, backend.CublasScratchCountsForTests.Total);
    }

    // Released from inside one engine's op while another's is running: waiting would only end at the timeout, and two threads
    // doing it to each other would both sit it out.
    [SkippableFact]
    public void An_engine_released_inside_another_engines_op_does_not_wait_for_the_rest()
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        using var busy = new DirectGpuTensorEngine(device);
        using var enclosing = new DirectGpuTensorEngine(device);
        var released = new DirectGpuTensorEngine(device);
        foreach (var engine in new[] { busy, enclosing })
            ((IEngine)engine).TensorMatMul(Filled(24, 32, 1), Filled(32, 16, 2)).ToArray();
        var result = ((IEngine)released).TensorMatMul(Filled(24, 32, 3), Filled(32, 16, 4));
        var expected = new CpuEngine().TensorMatMul(Filled(24, 32, 3), Filled(32, 16, 4)).ToArray();

        using var running = new ManualResetEventSlim();
        using var finish = new ManualResetEventSlim();
        var thread = new Thread(() =>
        {
            using (busy.EnterGpuOp())
            {
                running.Set();
                finish.Wait();
            }
        });
        thread.Start();
        running.Wait();
        var clock = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            using (enclosing.EnterGpuOp()) released.Dispose();
        }
        finally
        {
            finish.Set();
            thread.Join();
        }
        Assert.True(clock.Elapsed < TimeSpan.FromSeconds(10), $"The release took {clock.Elapsed}.");
        var actual = result.ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 4);
    }

    // One model can be unloaded while another records its step graph, when the streams cannot be waited for.
    [SkippableFact]
    public void Staging_released_during_a_capture_is_freed_by_the_next_release()
    {
        using var backend = OpenDevice();
        Skip.IfNot(((IGpuGraphCapture)backend).SupportsGraphCapture, "Needs graph capture.");
        var overlapped = (IOverlappedUploadBackend)backend;
        const int n = 4096;
        using var destination = backend.AllocateBuffer(new float[n]);
        using var other = backend.AllocateBuffer(new float[n]);
        Assert.True(overlapped.TryUploadOverlapped(new float[n], destination));
        var graph = backend.CaptureGraph(() =>
        {
            overlapped.ReleaseOverlappedUploads(destination.Handle);
            backend.Fill(other, 1f, n);
        });
        Assert.True(graph != IntPtr.Zero, ((IGpuGraphCapture)backend).LastCaptureFailure);
        try
        {
            Assert.Equal(1, backend.OverlappedUploadTargetsForTests);   // put off, not freed under the capture
            overlapped.ReleaseOverlappedUploads(other.Handle);
            Assert.Equal(0, backend.OverlappedUploadTargetsForTests);
        }
        finally
        {
            backend.DestroyCapturedGraph(graph);
        }
    }

    // The captures' workspace is their own: an eager product issued by another thread must not write where a graph does.
    [SkippableFact]
    public void Captured_products_do_not_use_an_eager_workspace()
    {
        using var backend = OpenDevice();
        Skip.IfNot(backend.IsCublasAvailable && ((IGpuGraphCapture)backend).SupportsGraphCapture, "Needs cuBLAS and graph capture.");
        const int n = 64;
        using var a = backend.AllocateBuffer(Filled(n, n, 1).ToArray());
        using var b = backend.AllocateBuffer(Filled(n, n, 2).ToArray());
        using var c = backend.AllocateBuffer(n * n);
        backend.Gemm(a, b, c, n, n, n);
        var expected = backend.DownloadBuffer(c);
        var graph = backend.CaptureGraph(() => backend.Gemm(a, b, c, n, n, n));
        Assert.True(graph != IntPtr.Zero, ((IGpuGraphCapture)backend).LastCaptureFailure);
        try
        {
            Assert.Equal(2, backend.CublasScratchCountsForTests.Total);   // the eager one and the captures'
            for (int i = 0; i < 3; i++)
            {
                backend.Fill(c, 0f, n * n);
                backend.LaunchCapturedGraph(graph);
                var replayed = backend.DownloadBuffer(c);
                for (int j = 0; j < expected.Length; j++) Assert.Equal(expected[j], replayed[j], 3);
            }
        }
        finally
        {
            backend.DestroyCapturedGraph(graph);
        }
    }

    private const float Marker = -98765f;

    // Freed device memory usually still holds the right numbers: whatever is free by now gets others.
    private static List<IGpuBuffer> OverwriteFreedMemory(CudaBackend backend, int size)
    {
        var marked = new List<IGpuBuffer>();
        for (int i = 0; i < 16; i++)
        {
            var buffer = backend.AllocateBuffer(size);
            backend.Fill(buffer, Marker, size);
            marked.Add(buffer);
        }
        backend.Synchronize();
        return marked;
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 4);
    }

    // Runs release while an op of the peer engine, which picked source up before, is still to read it: the op goes on once
    // the release either waits for it or is over.
    private static void ReleaseUnderAPeersRead(CudaBackend backend, DirectGpuTensorEngine peer, IGpuBuffer source, Action release)
    {
        var expected = backend.DownloadBuffer(source);
        float[]? read = null;
        bool waited = false, released = false;
        using var running = new ManualResetEventSlim();
        var op = new Thread(() =>
        {
            using (peer.EnterGpuOp())
            {
                running.Set();
                SpinWait.SpinUntil(() => peer.OpWaitersForTests > 0 || Volatile.Read(ref released), TimeSpan.FromSeconds(60));
                waited = !Volatile.Read(ref released);
                var marked = OverwriteFreedMemory(backend, source.Size);
                read = source.Handle == IntPtr.Zero ? Array.Empty<float>() : backend.DownloadBuffer(source);
                foreach (var buffer in marked) buffer.Dispose();
            }
        });
        op.Start();
        running.Wait();
        release();
        Volatile.Write(ref released, true);
        op.Join();
        AssertClose(expected, read!);
        Assert.True(waited, "The release did not wait for the op.");
    }

    private static CompiledTrainingPlan<float> TrainedPlan(DirectGpuTensorEngine engine)
    {
        IEngine ops = engine;
        var parameters = new[] { Filled(32, 24, 1), Filled(24, 24, 2), Filled(24, 24, 3), Filled(24, 16, 4) };
        CompiledTrainingPlan<float> plan;
        using (AiDotNetEngine.UseInCurrentContext(engine))
        {
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var y = Filled(8, 32, 5);
                foreach (var weights in parameters) y = ops.Tanh(ops.TensorMatMul(y, weights));
                plan = (CompiledTrainingPlan<float>)scope.CompileTraining(parameters, ops.ReduceSum(ops.TensorMultiply(y, y), null));
            }
            plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 0.001f);
            for (int step = 0; step < 4; step++) plan.Step().ToArray();
        }
        return plan;
    }

    [SkippableFact]
    public void A_peers_op_still_reads_a_pooled_gradient_when_its_plan_is_released()
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        using var peer = new DirectGpuTensorEngine(device);
        using var engine = new DirectGpuTensorEngine(device);
        var plan = TrainedPlan(engine);
        var gradient = plan.PooledGradientBuffers.First();
        ReleaseUnderAPeersRead(backend, peer, gradient, plan.Dispose);
        Assert.Equal(IntPtr.Zero, gradient.Handle);   // freed once the op was over
    }

    // The batch and the target live in buffers of the plan, whichever way its graph ended.
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_plans_input_buffers_are_freed_with_it_and_the_input_keeps_its_values(bool retireGraphFirst)
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(device);
        IEngine ops = engine;
        var weights = new[] { Filled(32, 16, 1) };
        var batch = Filled(8, 32, 5);
        var expected = batch.ToArray();
        CompiledTrainingPlan<float> plan;
        var buffers = new List<IGpuBuffer>();
        using (AiDotNetEngine.UseInCurrentContext(engine))
        {
            using (var scope = GraphMode.EnableTraining(weights))
            {
                var y = ops.Tanh(ops.TensorMatMul(batch, weights[0]));
                plan = (CompiledTrainingPlan<float>)scope.CompileTraining(weights, ops.ReduceSum(ops.TensorMultiply(y, y), null));
            }
            for (int round = 0; round < 2; round++)
            {
                plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 0.001f);   // retires a captured graph
                for (int step = 0; step < 4; step++) plan.Step().ToArray();
                buffers.Add(batch._gpuBuffer!);
            }
            if (retireGraphFirst) plan.ConfigureOptimizer(OptimizerType.Adam, learningRate: 0.001f);
        }
        Assert.All(buffers, Assert.NotNull);
        plan.Dispose();
        Assert.All(buffers, buffer => Assert.Equal(IntPtr.Zero, buffer.Handle));
        var marked = OverwriteFreedMemory(backend, 8 * 32);
        Assert.Equal(expected, batch.ToArray());
        AssertClose(expected.Select(v => v + v).ToArray(), ops.TensorAdd(batch, batch).ToArray());
        foreach (var buffer in marked) buffer.Dispose();
    }

    // Nobody can hold gradients the plan never handed out: neither a device copy nor a download is spent on them.
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Only_gradients_a_caller_was_given_are_kept_when_the_plan_and_its_engine_are_released(bool read)
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        var engine = new DirectGpuTensorEngine(device);
        var plan = TrainedPlan(engine);
        // The values of the last step, from a second plan trained alike: reading this one's would bring them to the host.
        float[][] expected;
        using (var other = new DirectGpuTensorEngine(device))
        using (var reference = TrainedPlan(other))
            expected = reference.Gradients.Select(gradient => gradient.ToArray()).ToArray();
        var given = read ? plan.Gradients : null;
        long bytes = plan.Parameters.Sum(parameter => 4L * parameter.Length);

        var buffers = plan.Parameters.Select(parameter => parameter.Grad!._gpuBuffer!).ToArray();
        Assert.All(buffers, buffer => Assert.NotEqual(IntPtr.Zero, buffer.Handle));

        long before = GpuLaunchProbe.ReadbackBytes;
        plan.Dispose();
        long planReadback = GpuLaunchProbe.ReadbackBytes - before;
        // On the device as long as a caller can want them there, and never left to a garbage collection.
        Assert.All(buffers, buffer => Assert.Equal(read, buffer.Handle != IntPtr.Zero));
        engine.Dispose();
        Assert.All(buffers, buffer => Assert.Equal(IntPtr.Zero, buffer.Handle));
        long engineReadback = GpuLaunchProbe.ReadbackBytes - before - planReadback;

        Assert.True(planReadback < 64, $"Releasing the plan read back {planReadback} bytes.");
        // The parameters the optimizer updated come home either way.
        Assert.Equal(read ? 2 * bytes : bytes, engineReadback);
        if (!read) Assert.Throws<ObjectDisposedException>(() => plan.Gradients);
        else
        {
            Assert.Equal(expected.Length, given!.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.Contains(expected[i], value => value != 0f);
                AssertClose(expected[i], given[i].ToArray());
            }
            Assert.Equal(given!, plan.Gradients);   // still readable: they were handed out
        }
    }

    [SkippableFact]
    public void The_loss_and_the_gradients_keep_their_values_when_their_plan_is_released()
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(device);
        var reference = TrainedPlan(engine);
        var plan = TrainedPlan(engine);   // the same steps, so the same values
        Tensor<float> loss, expectedLoss;
        using (AiDotNetEngine.UseInCurrentContext(engine))
        {
            expectedLoss = reference.Step();
            loss = plan.Step();
        }
        var gradients = plan.Gradients.ToArray();
        plan.Dispose();
        var marked = OverwriteFreedMemory(backend, 24 * 32);
        AssertClose(expectedLoss.ToArray(), loss.ToArray());
        for (int p = 0; p < gradients.Length; p++) AssertClose(reference.Gradients[p].ToArray(), gradients[p].ToArray());
        foreach (var buffer in marked) buffer.Dispose();
        reference.Dispose();
    }

    [SkippableFact]
    public void A_peers_op_still_reads_the_captured_output_when_its_engine_is_released()
    {
        using var backend = OpenDevice();
        Skip.IfNot(((IGpuGraphCapture)backend).SupportsGraphCapture, "Needs graph capture.");
        using var device = new DirectGpuEngine(backend);
        using var peer = new DirectGpuTensorEngine(device);
        var engine = new DirectGpuTensorEngine(device);
        var output = StableOutput(engine);
        var bound = output._gpuBuffer!;
        ReleaseUnderAPeersRead(backend, peer, bound, engine.Dispose);
        Assert.Equal(IntPtr.Zero, bound.Handle);
        AssertClose(new CpuEngine().TensorAdd(Filled(24, 32, 1), Filled(24, 32, 2)).ToArray(), output.ToArray());
    }

    private static Tensor<float> StableOutput(DirectGpuTensorEngine engine)
    {
        var sum = ((IEngine)engine).TensorAdd(Filled(24, 32, 1), Filled(24, 32, 2));
        engine.PrepareStableCaptureOutput(sum);
        var output = engine.WriteOutputToStableCapture(sum);
        Assert.NotSame(sum, output);
        return output;
    }

    // Nobody read them before the engine went: their values are only in its scratch.
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Outputs_bound_to_an_engines_scratch_keep_their_values_when_it_is_released(bool ownsDevice)
    {
        CudaBackend backend;
        DirectGpuTensorEngine engine;
        if (ownsDevice)
        {
            OpenDevice().Dispose();
            engine = new DirectGpuTensorEngine();
            Skip.IfNot(engine.GetBackend() is CudaBackend, "Needs CUDA as the default device.");
            backend = (CudaBackend)engine.GetBackend()!;
        }
        else
        {
            backend = OpenDevice();
            engine = new DirectGpuTensorEngine(new DirectGpuEngine(backend));
        }
        Skip.IfNot(((IGpuGraphCapture)backend).SupportsGraphCapture, "Needs graph capture.");
        var output = StableOutput(engine);
        var input = Filled(6, 40, 7);
        var normalized = new Tensor<float>(new float[6 * 40], new[] { 6, 40 });
        Tensor<float>? mean, variance;
        engine.SuspendActivationEviction();
        try
        {
            using (engine.EnterCompiledCapturePath())
                Assert.True(engine.TryLayerNormResidentInto(normalized, input, new Tensor<float>(Enumerable.Repeat(1f, 40).ToArray(), new[] { 40 }),
                    new Tensor<float>(new float[40], new[] { 40 }), 1e-5, out mean, out variance));
        }
        finally { engine.ResumeActivationEviction(); }

        engine.Dispose();
        var marked = ownsDevice ? new List<IGpuBuffer>() : OverwriteFreedMemory(backend, 24 * 32);
        if (!ownsDevice) marked.AddRange(OverwriteFreedMemory(backend, 6));
        AssertClose(new CpuEngine().TensorAdd(Filled(24, 32, 1), Filled(24, 32, 2)).ToArray(), output.ToArray());
        var values = input.ToArray();
        var rows = Enumerable.Range(0, 6).Select(row => values.Skip(row * 40).Take(40).ToArray()).ToArray();
        AssertClose(rows.Select(row => row.Average()).ToArray(), mean!.ToArray());
        AssertClose(rows.Select(row => row.Average(v => (v - row.Average()) * (v - row.Average()))).ToArray(), variance!.ToArray());
        foreach (var buffer in marked) buffer.Dispose();
        if (!ownsDevice) backend.Dispose();
    }

    // Unbinding a result does not unbind the tensors that share its buffer.
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Tensors_that_borrow_a_results_buffer_keep_their_values_when_its_engine_is_released(bool lentByAnotherEngine)
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        using var peer = new DirectGpuTensorEngine(device);
        var account = ((IDeviceMemoryAccounted)backend).MemoryAccount;
        var engine = new DirectGpuTensorEngine(device);
        var a = Filled(24, 32, 1);
        var b = Filled(24, 32, 2);
        var expected = new CpuEngine().TensorAdd(a, b).ToArray();
        var result = Tensor<float>.FromGpuBuffer(backend, backend.AllocateBuffer(expected), new[] { 24, 32 });
        engine.TrackOwnedResult(result, backend);
        var buffer = result.Buffer;
        var borrower = (lentByAnotherEngine ? peer : engine).ReshapeGpu(result, new[] { 32, 24 });
        var second = (lentByAnotherEngine ? peer : engine).ReshapeGpu(borrower, new[] { 768 });

        engine.Dispose();
        var marked = OverwriteFreedMemory(backend, 768);
        AssertClose(expected.Select(v => v + v).ToArray(), ((IEngine)peer).TensorAdd(borrower, borrower).ToArray());
        AssertClose(expected, borrower.ToArray());
        AssertClose(expected, second.ToArray());
        AssertClose(expected, result.ToArray());
        // The engine moves the borrowers it made itself; one another engine made, and may be using, keeps the buffer.
        Assert.Equal(lentByAnotherEngine, buffer.Handle != IntPtr.Zero);
        Assert.True(account.AllocatedBytes > 0);
        foreach (var other in marked) other.Dispose();
        GC.KeepAlive(borrower);
    }

    // Each waits for the other's running ops, and neither may be holding an op of its own while it does.
    [SkippableFact]
    public void Two_engines_and_their_plans_can_be_released_at_the_same_time()
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        var account = ((IDeviceMemoryAccounted)backend).MemoryAccount;
        var levels = new List<long>();
        var expected = new CpuEngine().TensorMatMul(Filled(24, 32, 3), Filled(32, 16, 4)).ToArray();
        for (int round = 0; round < 8; round++)
        {
            var engines = new[] { new DirectGpuTensorEngine(device), new DirectGpuTensorEngine(device) };
            var plans = engines.Select(TrainedPlan).ToArray();
            var results = engines.Select(engine => ((IEngine)engine).TensorMatMul(Filled(24, 32, 3), Filled(32, 16, 4))).ToArray();
            var took = new TimeSpan[2];
            var failures = new Exception?[2];
            using var together = new Barrier(2);
            var threads = Enumerable.Range(0, 2).Select(i => new Thread(() =>
            {
                try
                {
                    Assert.True(together.SignalAndWait(TimeSpan.FromSeconds(60)));
                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    plans[i].Dispose();
                    Assert.True(together.SignalAndWait(TimeSpan.FromSeconds(60)));
                    engines[i].Dispose();
                    took[i] = clock.Elapsed;
                }
                catch (Exception ex)
                {
                    failures[i] = ex;
                    together.RemoveParticipant();   // the other thread goes on alone
                }
            }) { IsBackground = true }).ToArray();
            foreach (var thread in threads) thread.Start();
            foreach (var thread in threads) Assert.True(thread.Join(TimeSpan.FromSeconds(180)), "A release did not end.");
            Assert.All(failures, Assert.Null);
            Assert.All(took, time => Assert.True(time < TimeSpan.FromSeconds(4), $"A release took {time}."));
            levels.Add(account.AllocatedBytes);
            var marked = OverwriteFreedMemory(backend, 24 * 16);
            foreach (var result in results) AssertClose(expected, result.ToArray());
            foreach (var buffer in marked) buffer.Dispose();
        }
        Assert.All(levels.Skip(1), level => Assert.True(level == levels[1], string.Join(", ", levels)));
    }

    // Each would wait for the op the other is in: neither waits, and the step's buffers go with their finalizers.
    [SkippableFact]
    public void Two_plans_released_inside_their_engines_ops_do_not_wait_for_each_other()
    {
        using var backend = OpenDevice();
        using var device = new DirectGpuEngine(backend);
        var engines = new[] { new DirectGpuTensorEngine(device), new DirectGpuTensorEngine(device) };
        var plans = engines.Select(TrainedPlan).ToArray();
        var took = new TimeSpan[2];
        using var together = new Barrier(2);
        var threads = Enumerable.Range(0, 2).Select(i => new Thread(() =>
        {
            using (engines[i].EnterGpuOp())
            {
                together.SignalAndWait();
                var clock = System.Diagnostics.Stopwatch.StartNew();
                plans[i].Dispose();
                took[i] = clock.Elapsed;
                together.SignalAndWait();
            }
        })).ToArray();
        foreach (var thread in threads) thread.Start();
        foreach (var thread in threads) thread.Join();
        foreach (var engine in engines) engine.Dispose();
        Assert.All(took, time => Assert.True(time < TimeSpan.FromSeconds(4), $"A release took {time}."));
    }

    [SkippableFact]
    public void A_refused_cublas_workspace_is_not_asked_for_again_at_every_product()
    {
        using var backend = OpenDevice();
        Skip.IfNot(backend.IsCublasAvailable, "Needs cuBLAS.");
        backend.FailCublasScratchForTests = true;
        int before = backend.CublasScratchAttemptsForTests;
        // This thread holds a workspace since the check above; another one needs its own.
        OnNewThread(() =>
        {
            for (int i = 0; i < 5; i++) Assert.Equal((false, false), backend.CublasBindingForTests);
        });
        Assert.Equal(1, backend.CublasScratchAttemptsForTests - before);
    }

    // A thread that used the backend keeps its handle's record: it must not keep the whole backend with it.
    [SkippableFact]
    public void A_disposed_backend_is_not_referenced_by_its_cublas_handles()
    {
        var backend = OpenDevice();
        Skip.IfNot(backend.IsCublasAvailable, "Needs cuBLAS.");
        using (var a = backend.AllocateBuffer(Filled(64, 64, 1).ToArray()))
        using (var c = backend.AllocateBuffer(64 * 64))
            backend.Gemm(a, a, c, 64, 64, 64);
        Assert.True(backend.CublasHandlesWithOwnerForTests > 0);
        backend.Dispose();
        Assert.Equal(0, backend.CublasHandlesWithOwnerForTests);
    }

    // Two captures preparing at once would each create the captures' scratch, and one would be lost.
    [SkippableFact]
    public void An_outside_capture_prepares_the_backend_only_once_no_other_capture_is_open()
    {
        using var backend = OpenDevice();
        Skip.IfNot(backend.IsCublasAvailable && ((IGpuGraphCapture)backend).SupportsGraphCapture, "Needs cuBLAS and graph capture.");
        int before = backend.CublasScratchCountsForTests.Total;
        var gate = CudaBackend.ExternalCaptureGate(backend)!;
        Exception? failure = null;
        var capture = new Thread(() =>
        {
            try
            {
                backend.EnsureContextCurrent();   // a scope works on its caller's current context
                using var scope = new CudaGraphScope(backend, backend.DefaultStream.Handle);
                scope.BeginCapture();
                scope.EndCapture();
            }
            catch (Exception ex) { failure = ex; }
        });
        lock (gate)
        {
            capture.Start();
            Assert.True(SpinWait.SpinUntil(() => (capture.ThreadState & ThreadState.WaitSleepJoin) != 0 || !capture.IsAlive
                || backend.CublasScratchCountsForTests.Total > before, TimeSpan.FromSeconds(30)));
            Assert.Equal(before, backend.CublasScratchCountsForTests.Total);
        }
        capture.Join();
        Assert.Null(failure);
        Assert.True(backend.CublasScratchCountsForTests.Total > before);
    }

    // The backend can serve many models in turn: staging kept per destination for its whole life grew with each one.
    [SkippableFact]
    public void ReleasingADestinationFreesItsStagingAndLaterUploadsStillArrive()
    {
        using var backend = OpenDevice();
        var overlapped = (IOverlappedUploadBackend)backend;
        var account = ((IDeviceMemoryAccounted)backend).MemoryAccount;
        const int n = 4096;
        using var destination = backend.AllocateBuffer(new float[n]);
        long before = account.AllocatedBytes;
        for (int round = 1; round <= 3; round++)
        {
            var data = Enumerable.Range(0, n).Select(i => (float)(round * 10000 + i)).ToArray();
            Assert.True(overlapped.TryUploadOverlapped(data, destination));
            Assert.True(overlapped.TryUploadOverlapped(data, destination));
            Assert.True(account.AllocatedBytes > before);
            overlapped.ReleaseOverlappedUploads(destination.Handle);
            Assert.Equal(before, account.AllocatedBytes);
            Assert.Equal(0, backend.OverlappedUploadTargetsForTests);
            Assert.Equal(data, backend.DownloadBuffer(destination));
        }
    }
}
