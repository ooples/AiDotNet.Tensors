using AiDotNet.Tensors.Engines;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// The module initializer no longer probes for a GPU when the assembly loads; it records that detection is owed
/// and <see cref="AiDotNetEngine.Current"/> runs it on its first read. A consumer that only calls the SIMD kernels
/// or the helpers therefore never pays for a probe. The check adopts a GPU only for a process that opted in
/// (<see cref="EngineOptions.AutoDetectGpu"/>, which this suite sets when it loads, or a required backend); without
/// an opt-in it leaves the CPU engine. These pin the ways the owed detection ends: the first read runs it, an engine
/// the caller chose or a reset to CPU cancels it, and the opt-in switch owes or withdraws it.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class DeferredGpuDetectionTests
{
    [Fact]
    public void The_first_read_of_current_runs_the_owed_detection()
    {
        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.DeferGpuAutoDetection(verbose: false);
            Assert.True(AiDotNetEngine.IsGpuAutoDetectionDeferred);

            var engine = AiDotNetEngine.Current;

            Assert.NotNull(engine);
            Assert.False(AiDotNetEngine.IsGpuAutoDetectionDeferred);
        }
        finally
        {
            AiDotNetEngine.Current = saved;
        }
    }

    [Fact]
    public void An_engine_the_caller_assigns_first_cancels_the_owed_detection()
    {
        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.DeferGpuAutoDetection(verbose: false);
            var cpu = new CpuEngine();

            AiDotNetEngine.Current = cpu;

            Assert.False(AiDotNetEngine.IsGpuAutoDetectionDeferred);
            Assert.Same(cpu, AiDotNetEngine.Current);
            Assert.True(AiDotNetEngine.IsCallerAssigned);
        }
        finally
        {
            AiDotNetEngine.Current = saved;
        }
    }

    [Fact]
    public void A_reset_to_cpu_cancels_the_owed_detection()
    {
        var saved = AiDotNetEngine.Current;
        try
        {
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            AiDotNetEngine.DeferGpuAutoDetection(verbose: false);

            AiDotNetEngine.ResetToCpu();

            Assert.False(AiDotNetEngine.IsGpuAutoDetectionDeferred);
            Assert.Same(cpu, AiDotNetEngine.Current);
        }
        finally
        {
            AiDotNetEngine.Current = saved;
        }
    }

    [Fact]
    public void An_explicit_detection_settles_what_was_owed()
    {
        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.DeferGpuAutoDetection(verbose: false);

            AiDotNetEngine.AutoDetectAndConfigureGpu(verbose: false);

            Assert.False(AiDotNetEngine.IsGpuAutoDetectionDeferred);
        }
        finally
        {
            AiDotNetEngine.Current = saved;
        }
    }

    /// <summary>
    /// The default: with no opt-in the owed startup check adopts nothing, so the process stays on the CPU engine
    /// whatever GPU the machine has (#2761: an OpenCL or Vulkan engine picked at startup changed results per machine).
    /// </summary>
    [Fact]
    public void Without_the_opt_in_the_owed_detection_leaves_the_cpu_engine()
    {
        var saved = AiDotNetEngine.Current;
        bool savedOptIn = EngineOptions.AutoDetectGpu;
        try
        {
            EngineOptions.AutoDetectGpu = false;
            AiDotNetEngine.ResetToCpu();
            AiDotNetEngine.DeferGpuAutoDetection(verbose: false);

            var engine = AiDotNetEngine.Current;

            Assert.False(engine.Is<DirectGpuTensorEngine>());
            Assert.False(AiDotNetEngine.IsGpuAutoDetectionDeferred);
        }
        finally
        {
            EngineOptions.AutoDetectGpu = savedOptIn;
            AiDotNetEngine.Current = saved;
        }
    }

    [Fact]
    public void The_opt_in_makes_the_detection_owed_and_withdrawing_it_cancels()
    {
        var saved = AiDotNetEngine.Current;
        bool savedOptIn = EngineOptions.AutoDetectGpu;
        try
        {
            EngineOptions.AutoDetectGpu = false;
            Assert.False(AiDotNetEngine.IsGpuAutoDetectionDeferred);

            EngineOptions.AutoDetectGpu = true;
            Assert.True(AiDotNetEngine.IsGpuAutoDetectionDeferred);

            EngineOptions.AutoDetectGpu = false;
            Assert.False(AiDotNetEngine.IsGpuAutoDetectionDeferred);
        }
        finally
        {
            EngineOptions.AutoDetectGpu = savedOptIn;
            AiDotNetEngine.Current = saved;
        }
    }

    /// <summary>
    /// A backend required after a read of Current settled on the CPU engine (no opt-in then) owes the check again, so
    /// the next read enforces the requirement instead of keeping the CPU engine the requirement rules out.
    /// </summary>
    [Fact]
    public void A_backend_required_after_the_first_read_owes_the_check_again()
    {
        var saved = AiDotNetEngine.Current;
        bool savedOptIn = EngineOptions.AutoDetectGpu;
        var savedRequired = AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend;
        try
        {
            EngineOptions.AutoDetectGpu = false;
            AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend = GpuBackendType.None;
            AiDotNetEngine.ResetToCpu();
            AiDotNetEngine.DeferGpuAutoDetection(verbose: false);
            Assert.False(AiDotNetEngine.Current.Is<DirectGpuTensorEngine>());
            Assert.False(AiDotNetEngine.IsGpuAutoDetectionDeferred);

            AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend = GpuBackendType.Hip;

            Assert.True(AiDotNetEngine.IsGpuAutoDetectionDeferred);
        }
        finally
        {
            AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend = savedRequired;
            EngineOptions.AutoDetectGpu = savedOptIn;
            AiDotNetEngine.Current = saved;
        }
    }

    /// <summary>An engine the caller assigned stands: requiring a backend afterwards does not owe a detection that would replace it.</summary>
    [Fact]
    public void A_backend_required_after_the_caller_assigned_an_engine_leaves_that_engine()
    {
        var saved = AiDotNetEngine.Current;
        var savedRequired = AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend;
        try
        {
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;

            AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend = GpuBackendType.Hip;

            Assert.False(AiDotNetEngine.IsGpuAutoDetectionDeferred);
            Assert.Same(cpu, AiDotNetEngine.Current);
        }
        finally
        {
            AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend = savedRequired;
            AiDotNetEngine.Current = saved;
        }
    }

    /// <summary>A required backend is its own opt-in: withdrawing the switch must not cancel the check it is owed.</summary>
    [Fact]
    public void Withdrawing_the_opt_in_keeps_the_check_a_required_backend_is_owed()
    {
        var saved = AiDotNetEngine.Current;
        bool savedOptIn = EngineOptions.AutoDetectGpu;
        var savedRequired = AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend;
        try
        {
            AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend = GpuBackendType.Hip;
            AiDotNetEngine.DeferGpuAutoDetection(verbose: false);

            EngineOptions.AutoDetectGpu = false;

            Assert.True(AiDotNetEngine.IsGpuAutoDetectionDeferred);
        }
        finally
        {
            AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend = savedRequired;
            EngineOptions.AutoDetectGpu = savedOptIn;
            AiDotNetEngine.Current = saved;
        }
    }
}
