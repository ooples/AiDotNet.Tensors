using System;
using System.Runtime.InteropServices;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// MetalNativeBindings.CreateNSString hands its caller an NSString to release. It used to return an autoreleased one
/// (stringWithUTF8String:), so every caller's release left a dangling pointer in the thread's autorelease pool, and the
/// pool's own release when it drained - at thread exit on a .NET thread - crashed the test host with SIGSEGV in
/// objc_release (Metal job of #1906, run 46493489091). Runs on the macOS job (metal.yml); skips elsewhere.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class MetalNSStringOwnershipTests
{
    private const string LibObjC = "/usr/lib/libobjc.A.dylib";

    [DllImport(LibObjC)]
    private static extern IntPtr objc_autoreleasePoolPush();

    [DllImport(LibObjC)]
    private static extern void objc_autoreleasePoolPop(IntPtr pool);

    // Long enough that the runtime cannot store it as a tagged pointer, which retain and release would ignore.
    private static readonly string Text = "kd_full_fwd_dense_f32 and a long tail so the string is a heap object " + new string('x', 64);

    private static void RequireMacOS() =>
        Skip.IfNot(RuntimeInformation.IsOSPlatform(OSPlatform.OSX), "The Objective-C runtime is only on macOS.");

    [SkippableFact]
    public void TheCreatedString_OutlivesTheAutoreleasePool_ItWasCreatedIn()
    {
        RequireMacOS();
        IntPtr pool = objc_autoreleasePoolPush();
        IntPtr ns;
        try
        {
            ns = MetalNativeBindings.CreateNSString(Text);
        }
        finally
        {
            // An autoreleased string is freed here; one the caller owns is not.
            objc_autoreleasePoolPop(pool);
        }

        Assert.NotEqual(IntPtr.Zero, ns);
        try
        {
            Assert.Equal(Text, MetalNativeBindings.GetStringFromNSString(ns));
        }
        finally
        {
            MetalNativeBindings.Release(ns);
        }
    }

    [SkippableFact]
    public void ReleasingTheCreatedStrings_OnAThreadThatThenExits_DoesNotOverRelease()
    {
        RequireMacOS();
        Exception? failure = null;
        var thread = new Thread(() =>
        {
            try
            {
                for (int i = 0; i < 256; i++)
                {
                    IntPtr ns = MetalNativeBindings.CreateNSString(Text + i);
                    Assert.NotEqual(IntPtr.Zero, ns);
                    MetalNativeBindings.Release(ns);
                }
            }
            catch (Exception ex)
            {
                failure = ex;
            }
            // The thread's implicit autorelease pool drains as it exits: it must hold none of the released strings.
        });
        thread.Start();
        thread.Join();
        Assert.Null(failure);
    }
}
