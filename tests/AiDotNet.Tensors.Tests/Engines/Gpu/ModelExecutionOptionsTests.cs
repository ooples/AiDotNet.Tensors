using System;
using System.Reflection;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines.Profiling;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Gpu;

// Compares the process-wide current engine before and after, which other tests replace.
[Collection("AiDotNetEngineCurrentState")]
public class ModelExecutionOptionsTests
{
    // Only the managed dispatch policy is under test. No native GPU discovery, storage or kernels.
    public class Device : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            var method = targetMethod ?? throw new InvalidOperationException();
            return method.Name switch
            {
                "get_IsAvailable" or "get_SupportsMultiStream" or "get_SupportsGraphCapture" => true,
                "get_GlobalMemoryBytes" => 1L << 30,
                "CreateStream" => DispatchProxy.Create<IGpuStream, Device>(),
                _ when method.ReturnType == typeof(void) => null,
                _ => method.ReturnType.IsValueType ? Activator.CreateInstance(method.ReturnType) : null
            };
        }
    }

    private static DirectGpuEngine CreateDevice() =>
        new DirectGpuEngine(DispatchProxy.Create<IAsyncGpuBackend, Device>());

    [Fact]
    public void EngineSnapshotsOptionsAndExplicitCallsTakePrecedence()
    {
        using var device = CreateDevice();
        var config = new GpuExecutionOptions
        {
            MinGpuElements = 200, MaxComputeStreams = 4, TransferStreams = 1,
            EnablePrefetch = false, EnableAutoFusion = false, MaxMemoryUsage = 0.35,
            EnableGraphCompilation = false, ExecutionMode = GpuExecutionMode.Eager
        };
        using var engine = DirectGpuTensorEngine.CreateForModel(device, config);
        config.MinGpuElements = 1;
        config.MaxComputeStreams = 2;
        Assert.False(engine.ShouldUseGpu(199));
        Assert.True(engine.ShouldUseGpu(200));
        using (var scope = engine.BeginGpuContext())
        {
            Assert.NotNull(scope);
            Assert.Equal(GpuExecutionMode.Eager, scope.EffectiveExecutionMode);
            Assert.Equal(0.35, scope.Options.MaxMemoryUsage);
            Assert.False(scope.Options.EnableGraphCompilation);
            scope.Options.MinGpuElements = 100;
            Assert.True(engine.ShouldUseGpu(100));
        }
        Assert.False(engine.ShouldUseGpu(100));
        using (var pool = engine.CreateStreamPool())
        {
            Assert.NotNull(pool);
            Assert.Equal(4, pool.GetMaxStreams(GpuStreamType.Compute));
            Assert.Equal(1, pool.GetMaxStreams(GpuStreamType.HostToDevice));
        }
        using (var scope = engine.BeginDeferredScope())
        {
            Assert.NotNull(scope);
            Assert.False(scope.Options.EnableAutoFusion);
            Assert.False(scope.Options.EnablePrefetch);
            Assert.Equal(200, scope.Options.MinGpuElements);
        }
        using (var scope = engine.BeginGpuContext(new GpuExecutionOptions { ForceGpu = true }))
        {
            Assert.NotNull(scope);
            Assert.True(engine.ShouldUseGpu(1));
        }
        Assert.False(engine.ShouldUseGpu(1));
    }

    [Fact]
    public void AContextCannotRedirectAnotherModelsDecisionsOrAllocations()
    {
        using var device = CreateDevice();
        using var first = DirectGpuTensorEngine.CreateForModel(device, new GpuExecutionOptions { MinGpuElements = 2 });
        using var second = DirectGpuTensorEngine.CreateForModel(device, new GpuExecutionOptions { MinGpuElements = 20 });
        using var context = first.BeginGpuContext();
        Assert.NotNull(context);
        Assert.True(first.ShouldUseGpu(5));
        Assert.False(second.ShouldUseGpu(5));
        Assert.Null(second.EmptyInContext<float>(new[] { 1 }));
        using (var child = second.BeginGpuContext())
        {
            Assert.NotNull(child);
            Assert.True(first.ShouldUseGpu(5));
            Assert.False(second.ShouldUseGpu(5));
        }
        Assert.Same(context, GpuExecutionContext.Current);
    }

    [Fact]
    public void ADeferredRecordingStaysWithItsOwningDispatcher()
    {
        using var device = CreateDevice();
        using var first = DirectGpuTensorEngine.CreateForModel(device, new GpuExecutionOptions());
        using var second = DirectGpuTensorEngine.CreateForModel(device, new GpuExecutionOptions());
        var physical = second.QueryBackend;
        Assert.NotNull(physical);
        using var parent = first.BeginDeferredScope();
        Assert.NotNull(parent);
        Assert.Same(parent.RecordingBackend, first.QueryBackend);
        Assert.Same(physical, second.QueryBackend);
        using (var child = second.BeginDeferredScope())
        {
            Assert.NotNull(child);
            Assert.Same(child.RecordingBackend, second.QueryBackend);
            Assert.Same(physical, first.QueryBackend);
        }
        Assert.Same(parent.RecordingBackend, first.QueryBackend);
        Assert.Same(physical, second.QueryBackend);
    }

    [Fact]
    public async Task ConcurrentModelsKeepTheirOwnThresholdAcrossAwaits()
    {
        var caller = AiDotNetEngine.PeekCurrent();
        var readyA = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var readyB = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        async Task Run(int threshold, TaskCompletionSource<bool> mine, Task other)
        {
            using var device = CreateDevice();
            using var engine = DirectGpuTensorEngine.CreateForModel(device,
                new GpuExecutionOptions { MinGpuElements = threshold });
            using var active = AiDotNetEngine.UseInCurrentContext(engine);
            mine.SetResult(true);
            await other;
            await Task.Yield();
            Assert.Same(engine, AiDotNetEngine.Current);
            Assert.Equal(threshold <= 10, engine.ShouldUseGpu(10));
            using var scope = engine.BeginGpuContext();
            Assert.NotNull(scope);
            Assert.Equal(threshold, scope.Options.MinGpuElements);
        }
        await Task.WhenAll(Run(2, readyA, readyB.Task), Run(20, readyB, readyA.Task));
        Assert.Same(caller, AiDotNetEngine.PeekCurrent());
    }

    [Fact]
    public void DisablingGraphCompilationCacheOrResidencySuppressesResidentReplayOnlyForThatModel()
    {
        var backend = DispatchProxy.Create<IGpuGraphCapture, Device>();
        using var device = new DirectGpuEngine(backend);
        using var defaults = DirectGpuTensorEngine.CreateForModel(device, new GpuExecutionOptions());
        static IGpuGraphCapture? PlanBackend(DirectGpuTensorEngine engine)
        {
            using var op = engine.EnterGpuOp();
            return engine.ResidentGraphBackend;
        }
        foreach (var config in new[]
        {
            new GpuExecutionOptions { EnableGraphCompilation = false },
            new GpuExecutionOptions { CacheCompiledGraphs = false },
            new GpuExecutionOptions { EnableGpuResidency = false },
            new GpuExecutionOptions { ExecutionMode = GpuExecutionMode.Eager }
        })
        {
            using var engine = DirectGpuTensorEngine.CreateForModel(device, config);
            Assert.Null(PlanBackend(engine));
            Assert.Equal(config.EnableGpuResidency, engine.AllowsResidentSteps);
            Assert.Same(backend, PlanBackend(defaults));
        }
    }

    [Fact]
    public async Task ModelProfilesFollowTheirOperationsAndIgnoreDisabledOrUnprofiledChildren()
    {
        var caller = PerformanceProfiler.Current;
        var first = PerformanceProfiler.CreateForModel();
        var second = PerformanceProfiler.CreateForModel();
        using (PerformanceProfiler.UseForModel(first))
        {
            await Task.Yield();
            var startedOnFirst = Profiler.OpScope("outer");
            using (PerformanceProfiler.UseForModel(second))
            {
                await Task.Yield();
                startedOnFirst.Dispose();
                using (Profiler.FusedOpScope("inner", new[] { "a", "b" })) { }
                // Exercise the CUDA label bridge without loading a driver or running any kernels.
                using (CudaDispatchPolicy.Scope("MatMul", useVendor: true)) { }
                second.Enabled = false;
                using (Profiler.OpScope("disabled")) { }
                second.Enabled = true;
            }
            using (PerformanceProfiler.UseForModel(null))
            {
                Assert.Same(PerformanceProfiler.Instance, PerformanceProfiler.Current);
                using (Profiler.OpScope("unprofiled")) { }
            }
            Assert.Same(first, PerformanceProfiler.Current);
        }
        Assert.Same(caller, PerformanceProfiler.Current);
        Assert.Equal("outer", Assert.Single(first.GetAllStats()).OperationName);
        Assert.Equal(2, second.GetAllStats().Length);
        Assert.NotNull(second.GetStats("inner"));
        Assert.NotNull(second.GetStats("MatMul.cuBLAS"));
    }

    [Fact]
    public async Task SimultaneousProfilesDoNotLeakToOtherModelsOrDetachedContinuations()
    {
        var caller = PerformanceProfiler.Current;
        async Task Run(string name)
        {
            var resume = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var profile = PerformanceProfiler.CreateForModel();
            Task detached;
            using (PerformanceProfiler.UseForModel(profile))
            {
                detached = Task.Run(async () =>
                {
                    await resume.Task;
                    Assert.NotSame(profile, PerformanceProfiler.Current);
                });
                await Task.Yield();
                using (Profiler.OpScope(name)) { }
                Assert.Equal(name, Assert.Single(profile.GetAllStats()).OperationName);
            }
            Assert.Same(caller, PerformanceProfiler.Current);
            resume.TrySetResult(true);
            await detached;
        }
        await Task.WhenAll(Run("first"), Run("second"));
        Assert.Same(caller, PerformanceProfiler.Current);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task CompilationPolicyFlowsIndependentlyAndHonorsExplicitGlobalOptOuts(bool readEveryTime)
    {
        var previous = ModelCompilationPolicy.Current;
        var flag = new LegacyEnvironmentOption<bool>("AIDOTNET_TEST_NO_MODEL_OVERRIDE", "ModelTest", false,
            bool.Parse, readEveryTime);
        Assert.False(flag.Value);
        Assert.True(flag.ValueWithDefault(true));
        async Task Check(bool graphs, bool deterministic)
        {
            var model = new ModelCompilationPolicy(allowTf32: !deterministic, enableCudaGraphs: graphs, deterministic);
            ModelCompilationPolicy.Current = model;
            try
            {
                await Task.Yield();
                Assert.Same(model, ModelCompilationPolicy.Current);
                Assert.Equal(graphs, ModelCompilationPolicy.GraphEnabled(flag));
                Assert.Equal(deterministic, CpuParallelSettings.DeterministicReductions);
                using (TensorCodecOptions.Push(null))
                    Assert.Equal(deterministic, BlasProvider.IsDeterministicMode);
                if (deterministic)
                {
                    Assert.False(CudaDispatchPolicy.AllowTF32);
                    Assert.False(CudaDispatchPolicy.ConvReducedPrecisionTF32);
                }
            }
            finally
            {
                ModelCompilationPolicy.Current = previous;
            }
        }
        await Task.WhenAll(Check(true, true), Check(false, false));
        Assert.Same(previous, ModelCompilationPolicy.Current);
        Assert.False(flag.IsSet);
        flag.Set(false);
        Assert.False(flag.ValueWithDefault(true));
        flag.Set(true);
        Assert.True(flag.ValueWithDefault(false));
        flag.Clear();
        Assert.True(flag.ValueWithDefault(true));
    }

    [Fact]
    public void InvalidOptionsAreRejectedBeforeOpeningTheDevice()
    {
        Assert.ThrowsAny<ArgumentException>(() =>
            DirectGpuTensorEngine.CreateForModel(null, new GpuExecutionOptions { MaxMemoryUsage = double.NaN }));
        Assert.ThrowsAny<ArgumentException>(() =>
            DirectGpuTensorEngine.CreateForModel(null, new GpuExecutionOptions { ExecutionMode = (GpuExecutionMode)99 }));
    }
}
