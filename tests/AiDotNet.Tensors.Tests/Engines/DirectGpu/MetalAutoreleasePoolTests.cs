using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// A .NET thread has no autorelease pool of its own; what Metal autoreleases on it went to the implicit per-thread pool,
/// which drains only when the thread exits. A long-lived thread therefore kept every command buffer and encoder it ever
/// made alive (with the MTLBuffers they reference): the Metal job's test host reached 7.6 GB. The command queue now
/// retains what it keeps and drains a pool around each call, so a command buffer and its encoder are freed once the
/// buffer is handed back, on a thread that keeps running. Runs on the macOS job (metal.yml); skips elsewhere.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class MetalAutoreleasePoolTests
{
    private const string LibObjC = "/usr/lib/libobjc.A.dylib";

    // Forms a weak reference, or stores nil when the object's class does not allow one (instead of aborting).
    [DllImport(LibObjC)]
    private static extern IntPtr objc_initWeakOrNil(IntPtr location, IntPtr value);

    [DllImport(LibObjC)]
    private static extern IntPtr objc_loadWeakRetained(IntPtr location);

    [DllImport(LibObjC)]
    private static extern void objc_destroyWeak(IntPtr location);

    private static MetalDevice RequireDevice()
    {
        Skip.IfNot(RuntimeInformation.IsOSPlatform(OSPlatform.OSX), "Metal is only available on macOS.");
        var device = new MetalDevice();
        if (!device.IsAvailable)
        {
            device.Dispose();
            Skip.If(true, "No Metal device.");
        }
        return device;
    }

    private static WeakObjC Weak(IntPtr obj)
    {
        try
        {
            return new WeakObjC(obj);
        }
        catch (EntryPointNotFoundException)
        {
            Skip.If(true, "This Objective-C runtime has no objc_initWeakOrNil.");
            throw;
        }
    }

    /// <summary>A weak reference to <paramref name="obj"/> in unmanaged memory (the runtime registers its address).</summary>
    private sealed class WeakObjC : IDisposable
    {
        private IntPtr _slot;

        public WeakObjC(IntPtr obj)
        {
            _slot = Marshal.AllocHGlobal(IntPtr.Size);
            Marshal.WriteIntPtr(_slot, IntPtr.Zero);
            Formed = objc_initWeakOrNil(_slot, obj) != IntPtr.Zero;
        }

        public bool Formed { get; }

        public bool IsAlive
        {
            get
            {
                IntPtr strong = objc_loadWeakRetained(_slot);
                if (strong == IntPtr.Zero) return false;
                MetalNativeBindings.Release(strong);
                return true;
            }
        }

        /// <summary>Whether the object is freed within <paramref name="timeout"/>: Metal may hold a completed command
        /// buffer briefly while it finishes its own bookkeeping, never indefinitely.</summary>
        public bool IsFreedWithin(TimeSpan timeout)
        {
            var clock = Stopwatch.StartNew();
            while (IsAlive)
            {
                if (clock.Elapsed > timeout) return false;
                Thread.Sleep(10);
            }
            return true;
        }

        public void Dispose()
        {
            if (_slot == IntPtr.Zero) return;
            objc_destroyWeak(_slot);
            Marshal.FreeHGlobal(_slot);
            _slot = IntPtr.Zero;
        }
    }

    [SkippableFact]
    public void ACommandBufferAndItsEncoder_AreFreed_OnceReturned_OnALiveThread()
    {
        using var device = RequireDevice();
        using var queue = new MetalCommandQueue(device);
        IntPtr commandBuffer = queue.CreateCommandBuffer();
        Assert.NotEqual(IntPtr.Zero, commandBuffer);
        IntPtr encoder = queue.CreateComputeEncoder(commandBuffer);
        Assert.NotEqual(IntPtr.Zero, encoder);
        using var weakBuffer = Weak(commandBuffer);
        using var weakEncoder = Weak(encoder);
        MetalCommandQueue.EndEncoding(encoder);
        MetalCommandQueue.Commit(commandBuffer);
        MetalCommandQueue.WaitUntilCompleted(commandBuffer);
        if (!weakBuffer.Formed || !weakEncoder.Formed)
        {
            queue.ReturnCommandBuffer(commandBuffer);
            Skip.If(true, "This runtime's command buffers or encoders refuse weak references.");
        }
        Assert.Null(MetalCommandQueue.GetError(commandBuffer));
        // Still ours until handed back.
        Assert.True(weakBuffer.IsAlive);
        queue.ReturnCommandBuffer(commandBuffer);

        Assert.True(weakBuffer.IsFreedWithin(TimeSpan.FromSeconds(10)),
            "The command buffer outlived its return: an autoreleased reference is still held by this thread's pool.");
        Assert.True(weakEncoder.IsFreedWithin(TimeSpan.FromSeconds(10)),
            "The encoder outlived its command buffer: an autoreleased reference is still held by this thread's pool.");
    }

    [SkippableFact]
    public void TheScopedEncoderTheBackendUses_FreesItsCommandBuffer_OnALiveThread()
    {
        using var device = RequireDevice();
        using var queue = new MetalCommandQueue(device);
        for (int round = 0; round < 3; round++)
        {
            WeakObjC weakBuffer;
            using (var scope = queue.CreateScopedComputeEncoder())
            {
                weakBuffer = Weak(scope.CommandBuffer);
            }
            using (weakBuffer)
            {
                Skip.IfNot(weakBuffer.Formed, "This runtime's command buffers refuse weak references.");
                Assert.True(weakBuffer.IsFreedWithin(TimeSpan.FromSeconds(10)),
                    $"Round {round}: the scoped encoder's command buffer was not freed after it completed.");
            }
        }
    }
}
