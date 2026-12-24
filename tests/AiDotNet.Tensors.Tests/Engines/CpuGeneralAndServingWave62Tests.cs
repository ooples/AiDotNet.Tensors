using System;
using System.Collections.Generic;
using System.IO;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu.Telemetry;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.Gpu.Graph;
using AiDotNet.Tensors.Helpers.Autotune.TunedKernels;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave62Tests
{
    [Fact]
    public void TunedKernelProfiles_TryLookupAndExport_MatchWildcardAndExactDevices()
    {
        TunedKernelProfiles.ClearRuntimeProfiles();
        try
        {
            string json = @"{
                ""schemaVersion"": 1,
                ""device"": ""cpu:avx2:*"",
                ""entries"": [
                    { ""op"": ""Softmax"", ""shape"": ""f32:128x64"", ""deterministic"": true, ""candidate"": ""tuned.softmax.v1"", ""speedup"": 2.5 }
                ]
            }";
            TunedKernelProfiles.AddProfile(json);

            var shape = TunedShape.Create(TunedKernelDType.Float32, new[] { 128, 64 });
            Assert.True(TunedKernelProfiles.TryLookup(TunedKernelOp.Softmax, "cpu:avx2:test-node", in shape, true, out var cid));
            Assert.Equal("tuned.softmax.v1", cid);
            Assert.False(TunedKernelProfiles.TryLookup(TunedKernelOp.Softmax, "cpu:sse2:other", in shape, true, out _));

            var decisions = new[]
            {
                new TunedKernelDecision(
                    TunedKernelOp.Softmax, "cpu:avx2:test-node", shape, "tuned.softmax.v1", TunedKernelOrigin.Builtin,
                    TunedKernelDecisionReason.Tuned, "ref", 1.0, 0.4, 2.5, 2.2, 1.02, 1e-6, Array.Empty<string>())
            };
            string exported = TunedKernelProfiles.ExportProfile("cpu:avx2:test-node", decisions, true);
            Assert.Contains("tuned.softmax.v1", exported);
            Assert.Contains("f32:128x64", exported);
        }
        finally
        {
            TunedKernelProfiles.ClearRuntimeProfiles();
        }
    }

    [Fact]
    public void GpuProfileCache_CaseInsensitiveLookupAndDiskRoundTrip_Succeed()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "aidotnet_wave62_" + Guid.NewGuid().ToString("N"));
        try
        {
            var cache = new GpuProfileCache(tempDir);
            cache.SetProfile("TestVendor", "TestModel", 128, 2048, "{\"tile\":32}", 4200.0, 82.5);
            cache.Flush();

            var hit = cache.GetProfile("testvendor", "TESTMODEL", 128, 2048);
            Assert.NotNull(hit);
            Assert.Equal(4200.0, hit.MeasuredGflops, 6);
            Assert.Null(cache.GetProfile("TestVendor", "TestModel", 256, 2048));

            var reloaded = new GpuProfileCache(tempDir);
            var hit2 = reloaded.GetProfile("TESTVENDOR", "testmodel", 128, 2048);
            Assert.NotNull(hit2);
            Assert.Equal("{\"tile\":32}", hit2.ConfigJson);
        }
        finally
        {
            try { if (Directory.Exists(tempDir)) Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public void GpuProfileCache_FlushRetriesAfterWriteFailure()
    {
        string directory = Path.Combine(Path.GetTempPath(), "aidotnet_retry_" + Guid.NewGuid().ToString("N"));
        try
        {
            // A regular file at the directory path prevents every writer from creating the cache.
            File.WriteAllText(directory, "temporary obstruction");
            var cache = new GpuProfileCache(directory);
            cache.SetProfile("Vendor", "Model", 128, 2048, "{\"tile\":32}", 4200.0, 82.5);
            cache.Flush();
            Assert.NotNull(cache.GetProfile("Vendor", "Model", 128, 2048));

            File.Delete(directory);
            cache.Flush(); // Retry the same snapshot without another SetProfile.
            var saved = new GpuProfileCache(directory).GetProfile("Vendor", "Model", 128, 2048);
            Assert.NotNull(saved);
            Assert.Equal("{\"tile\":32}", saved.ConfigJson);
        }
        finally
        {
            if (File.Exists(directory)) File.Delete(directory);
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void GpuProfileCache_FlushPersistsLatestQueuedUpdateAndClear()
    {
        string directory = Path.Combine(Path.GetTempPath(), "aidotnet_order_" + Guid.NewGuid().ToString("N"));
        try
        {
            var cache = new GpuProfileCache(directory);
            for (int i = 1; i <= 32; i++)
                cache.SetProfile("Vendor", "Model", 128, 2048, "{}", i, 82.5);

            cache.Flush();
            var saved = new GpuProfileCache(directory).GetProfile("Vendor", "Model", 128, 2048);
            Assert.NotNull(saved);
            Assert.Equal(32.0, saved.MeasuredGflops);

            cache.SetProfile("Vendor", "Model", 128, 2048, "{}", 33.0, 82.5);
            cache.Clear();
            cache.Flush();
            Assert.Empty(new GpuProfileCache(directory).GetAllProfiles());
        }
        finally
        {
            if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void GraphCompiler_DefaultPasses_AreSortedAndToggleable()
    {
        var compiler = new GraphCompiler(new GpuExecutionOptions());
        Assert.True(compiler.Passes.Count >= 4);
        for (int i = 1; i < compiler.Passes.Count; i++)
        {
            Assert.True(compiler.Passes[i - 1].Priority <= compiler.Passes[i].Priority);
        }

        string firstName = compiler.Passes[0].Name;
        compiler.SetPassEnabled(firstName, false);
        Assert.False(compiler.Passes[0].IsEnabled);
        compiler.SetPassEnabled(firstName, true);
        Assert.True(compiler.Passes[0].IsEnabled);
    }

    [Fact]
    public void SpatialAttentionHigherOrder_MaxPool2D_SecondOrderMatchesFiniteDifferences()
    {
        var eng = AiDotNetEngine.Current;
        var x = new Tensor<double>(new double[]
        {
            0.1, 0.9, 0.3, 0.4,
            0.8, 0.2, 0.7, 0.5,
            0.6, 0.1, 0.2, 1.2,
            0.3, 0.5, 0.4, 0.9
        }, new[] { 1, 1, 4, 4 });

        Tensor<double> Pool(IReadOnlyList<Tensor<double>> xs)
            => eng.MaxPool2D(xs[0], 2, 2, 0);

        var res = GradCheck.GradGradCheckMany<double>(
            Pool, new[] { x }, new GradCheckOptions { Engine = eng, Seed = 41 });
        Assert.True(res.Passed, res.ToString());
    }
}
