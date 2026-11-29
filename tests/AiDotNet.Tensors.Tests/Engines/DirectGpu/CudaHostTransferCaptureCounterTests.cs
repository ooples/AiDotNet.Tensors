using System;
using System.Collections.Generic;
using System.Reflection;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// <see cref="CudaBackend.HostTransfersDuringCapture"/> backs the compiled-step tests' "the capture made no host
/// transfer" assertion, so every host transfer entry point (and every synchronous allocation) must count while the thread
/// captures - under this backend's stream capture and under a capture tracked only by the thread's capture depth - and
/// none may count outside a capture.
/// </summary>
[Collection("DirectGpuSerial")]
public class CudaHostTransferCaptureCounterTests
{
    private const int N = 64;

    private static CudaBackend OpenBackendOrSkip()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA driver or NVRTC is unavailable.");
        var backend = new CudaBackend();
        if (!backend.IsAvailable)
        {
            string reason = backend.InitializationError ?? "no error was recorded";
            backend.Dispose();
            throw new InvalidOperationException("CUDA was detected, but the CUDA backend failed to initialize: " + reason);
        }
        return backend;
    }

    /// <summary>Every transfer entry point, over buffers made up front (none is allocated or disposed inside a call).</summary>
    private static List<(string Name, Action Call)> EntryPoints(CudaBackend backend, List<IDisposable> owned)
    {
        T Own<T>(T d) where T : IDisposable { owned.Add(d); return d; }
        var floats = Own(backend.AllocateBuffer(new float[N]));
        var ints = Own(backend.AllocateIntBuffer(new int[N]));
        var bytes = Own(backend.AllocateByteBuffer(N));
        var staging = Own(((IGradientHostStagingSource)backend).TryCreateGradientHostStaging(N)
            ?? throw new InvalidOperationException("The CUDA backend did not create gradient host staging."));
        var readback = ((IDeviceReadbackFactory)backend).CreateReadback(sizeof(float));
        if (readback is IDisposable disposableReadback) owned.Add(disposableReadback);
        var stream = backend.DefaultStream;
        var created = new List<IGpuBuffer>();
        owned.Add(new DisposeAll(created));
        return new List<(string, Action)>
        {
            ("AllocateBuffer(float[])", () => created.Add(backend.AllocateBuffer(new float[N]))),
            ("AllocateIntBuffer(int[])", () => created.Add(backend.AllocateIntBuffer(new int[N]))),
            ("AllocateBufferAsync(float[])", () => created.Add(backend.AllocateBufferAsync(new float[N], stream))),
            ("DownloadBuffer", () => backend.DownloadBuffer(floats)),
            ("DownloadBuffer(float[])", () => backend.DownloadBuffer(floats, new float[N])),
            ("DownloadIntBuffer", () => backend.DownloadIntBuffer(ints, new int[N])),
            ("DownloadByteBuffer", () => backend.DownloadByteBuffer(bytes, N)),
            ("UploadByteBuffer", () => backend.UploadByteBuffer(bytes, new byte[N])),
            ("DownloadBytes", () => backend.DownloadBytes(bytes, N)),
            ("UploadBytes", () => backend.UploadBytes(bytes, new byte[N])),
            ("UploadBufferInPlace", () => backend.UploadBufferInPlace(new float[N], floats)),
            ("UploadIntBufferInPlace", () => backend.UploadIntBufferInPlace(new int[N], ints)),
            ("UploadBufferAsync(float[])", () => backend.UploadBufferAsync(new float[N], floats, stream)),
            ("UploadBufferAsync(span)", () => backend.UploadBufferAsync(new ReadOnlySpan<float>(new float[N]), floats, stream)),
            ("DownloadBufferAsync", () => backend.DownloadBufferAsync(floats, new float[N], stream)),
            ("TryUploadOverlapped", () => ((IOverlappedUploadBackend)backend).TryUploadOverlapped(new float[N], floats)),
            ("GradientStaging.EnqueueDownload", () => staging.EnqueueDownload(floats, 0, N)),
            ("GradientStaging.EnqueueUpload", () => staging.EnqueueUpload(floats, 0, N)),
            ("Readback.Enqueue", () => readback.Enqueue(floats, sizeof(float))),
        };
    }

    private sealed class DisposeAll : IDisposable
    {
        private readonly List<IGpuBuffer> _buffers;
        public DisposeAll(List<IGpuBuffer> buffers) => _buffers = buffers;
        public void Dispose() { foreach (var b in _buffers) b.Dispose(); }
    }

    private static readonly FieldInfo CaptureDepth =
        typeof(CudaBackend).GetField("t_captureDepth", BindingFlags.NonPublic | BindingFlags.Static)
        ?? throw new InvalidOperationException("CudaBackend.t_captureDepth not found.");

    /// <summary>Runs <paramref name="call"/> with only the thread's capture depth raised (no stream capture open).</summary>
    private static void UnderCaptureDepth(Action call)
    {
        int before = (int)CaptureDepth.GetValue(null)!;
        CaptureDepth.SetValue(null, before + 1);
        try { call(); }
        finally { CaptureDepth.SetValue(null, before); }
    }

    [SkippableFact]
    public void Every_transfer_entry_point_counts_under_a_capture_depth_and_none_counts_outside_a_capture()
    {
        using var backend = OpenBackendOrSkip();
        var owned = new List<IDisposable>();
        try
        {
            var entries = EntryPoints(backend, owned);
            foreach (var (name, call) in entries)
            {
                long before = backend.HostTransfersDuringCapture;
                call();
                backend.Synchronize();
                Assert.True(backend.HostTransfersDuringCapture == before, $"{name} counted outside a capture");
            }
            foreach (var (name, call) in entries)
            {
                long before = backend.HostTransfersDuringCapture;
                UnderCaptureDepth(call);
                backend.Synchronize();
                Assert.True(backend.HostTransfersDuringCapture > before, $"{name} did not count under a capture depth");
            }
        }
        finally
        {
            backend.Synchronize();
            foreach (var d in owned) d?.Dispose();
        }
    }

    [SkippableFact]
    public void A_synchronous_allocation_counts_under_a_capture_depth()
    {
        using var backend = OpenBackendOrSkip();
        var asyncAlloc = typeof(CudaBackend).GetField("_asyncAlloc", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("CudaBackend._asyncAlloc not found.");
        bool wasAsync = (bool)asyncAlloc.GetValue(backend)!;
        asyncAlloc.SetValue(backend, false);   // the synchronous cuMemAlloc path
        IGpuBuffer? outside = null, inside = null;
        try
        {
            long before = backend.HostTransfersDuringCapture;
            outside = backend.AllocateByteBuffer(N);
            Assert.Equal(before, backend.HostTransfersDuringCapture);
            UnderCaptureDepth(() => inside = backend.AllocateByteBuffer(N));
            Assert.True(backend.HostTransfersDuringCapture > before, "a synchronous cuMemAlloc did not count under a capture depth");
        }
        finally
        {
            outside?.Dispose();
            inside?.Dispose();
            asyncAlloc.SetValue(backend, wasAsync);
        }
    }

    /// <summary>Under this backend's own stream capture the synchronous entry points count (each aborts the capture).</summary>
    [SkippableFact]
    public void Synchronous_transfer_entry_points_count_under_a_stream_capture()
    {
        using var backend = OpenBackendOrSkip();
        var owned = new List<IDisposable>();
        try
        {
            var synchronous = new HashSet<string>
            {
                "AllocateBuffer(float[])", "AllocateIntBuffer(int[])", "DownloadBuffer", "DownloadBuffer(float[])",
                "DownloadIntBuffer", "DownloadByteBuffer", "UploadByteBuffer", "DownloadBytes", "UploadBytes",
                "UploadBufferInPlace", "UploadIntBufferInPlace", "TryUploadOverlapped",
            };
            foreach (var (name, call) in EntryPoints(backend, owned))
            {
                if (!synchronous.Contains(name)) continue;
                long before = backend.HostTransfersDuringCapture;
                IntPtr graph = backend.CaptureGraph(() => call());
                if (graph != IntPtr.Zero) backend.DestroyCapturedGraph(graph);
                backend.Synchronize();
                Assert.True(backend.HostTransfersDuringCapture > before, $"{name} did not count under a stream capture");
            }
        }
        finally
        {
            backend.Synchronize();
            foreach (var d in owned) d?.Dispose();
        }
    }
}
