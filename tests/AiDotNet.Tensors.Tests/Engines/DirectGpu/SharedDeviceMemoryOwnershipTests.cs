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
        Skip.If(graph == IntPtr.Zero, "The product was not capturable here.");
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
