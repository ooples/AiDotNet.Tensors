// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.IO;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// A device reader of a pool entry's pinned bytes (a page-locked registration) must have released them before the GC
/// may move them. A reader whose release fails keeps the bytes pinned and its place, so a later release retries it.
/// </summary>
// Not parallel: the dispose test adds a throwing listener to the process-wide Trace.Listeners.
[Collection("EngineCurrentGlobalState")]
public class StreamingPoolPinReleaseTests
{
    private static StreamingTensorPool NewPool(out string dir)
    {
        dir = Path.Combine(Path.GetTempPath(), "aidotnet-pin-release-" + Guid.NewGuid().ToString("N"));
        return new StreamingTensorPool(new GpuOffloadOptions
        {
            StreamingBackingStorePath = dir,
            StreamingPoolMaxResidentBytes = 1L << 20,
        });
    }

    [Fact]
    public void A_failed_reader_release_keeps_the_bytes_pinned_until_a_retry_succeeds()
    {
        using var pool = NewPool(out _);
        long handle = pool.Register(new byte[256]);
        var owner = new object();
        int releases = 0;
        bool failRelease = true;
        Assert.True(pool.TryReadResidentPinned(handle, owner,
            _ =>
            {
                releases++;
                if (failRelease) throw new InvalidOperationException("device still registered");
            },
            (_, _) => { }));
        Assert.True(pool.IsResidentPinned(handle));

        var ex = Assert.Throws<InvalidOperationException>(() => pool.Unregister(handle));
        Assert.Equal("device still registered", ex.Message);
        // The release failed: the bytes stay pinned and the entry stays, so the retry below can finish it.
        Assert.True(pool.IsResidentPinned(handle));

        failRelease = false;
        pool.Unregister(handle);
        Assert.Equal(2, releases);
        Assert.False(pool.IsResidentPinned(handle));
    }

    [Fact]
    public void Dispose_finishes_its_cleanup_when_a_trace_listener_throws()
    {
        var pool = NewPool(out string dir);
        long handle = pool.Register(new byte[256]);
        Assert.True(pool.TryReadResidentPinned(handle, new object(),
            _ => throw new InvalidOperationException("device still registered"), (_, _) => { }));
        var listener = new ThrowingListener();
        System.Diagnostics.Trace.Listeners.Add(listener);
        try
        {
            pool.Dispose();
        }
        finally
        {
            System.Diagnostics.Trace.Listeners.Remove(listener);
        }
        Assert.True(listener.Called);
        Assert.Equal(0, pool.ResidentBytes);
        // The pool's backing directory (under the configured path) is deleted.
        Assert.Empty(Directory.Exists(dir) ? Directory.GetDirectories(dir) : Array.Empty<string>());
    }

    private sealed class ThrowingListener : System.Diagnostics.TraceListener
    {
        public bool Called;
        public override void Write(string? message) { Called = true; throw new InvalidOperationException("listener"); }
        public override void WriteLine(string? message) { Called = true; throw new InvalidOperationException("listener"); }
        public override void TraceEvent(System.Diagnostics.TraceEventCache? eventCache, string source,
            System.Diagnostics.TraceEventType eventType, int id, string? message)
        {
            Called = true;
            throw new InvalidOperationException("listener");
        }
    }
}
