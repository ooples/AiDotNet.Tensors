using System;
using System.Collections.Generic;
using System.Reflection;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;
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

    private static readonly FieldInfo PostCaptureReleases =
        typeof(CudaBackend).GetField("t_postCaptureReleases", BindingFlags.NonPublic | BindingFlags.Static)
        ?? throw new InvalidOperationException("CudaBackend.t_postCaptureReleases not found.");

    private static readonly FieldInfo RuntimeCaptureDepth =
        typeof(DirectPtxRuntime).GetField("t_captureDepth", BindingFlags.NonPublic | BindingFlags.Static)
        ?? throw new InvalidOperationException("DirectPtxRuntime.t_captureDepth not found.");

    /// <summary>Runs <paramref name="call"/> with only the thread's CUDA backend capture depth raised (no stream capture
    /// open), then runs the releases a capture would have run when it ended.</summary>
    private static void UnderCaptureDepth(Action call) => UnderDepth(CaptureDepth, call);

    /// <summary>As <see cref="UnderCaptureDepth"/>, for the thread's Direct-PTX runtime capture depth.</summary>
    private static void UnderRuntimeCaptureDepth(Action call) => UnderDepth(RuntimeCaptureDepth, call);

    private static void UnderDepth(FieldInfo depth, Action call)
    {
        int before = (int)depth.GetValue(null)!;
        depth.SetValue(null, before + 1);
        try { call(); }
        finally
        {
            depth.SetValue(null, before);
            if ((int)CaptureDepth.GetValue(null)! == 0 && PostCaptureReleases.GetValue(null) is List<Action> releases)
            {
                PostCaptureReleases.SetValue(null, null);
                foreach (var release in releases) release();
            }
        }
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

    /// <summary>A byte-buffer copy is one host transfer: the wrappers and the raw byte copies they call count it once.</summary>
    [SkippableFact]
    public void Each_byte_copy_counts_exactly_once_under_a_capture_depth()
    {
        using var backend = OpenBackendOrSkip();
        using var bytes = backend.AllocateByteBuffer(N);
        var calls = new (string Name, Action Call)[]
        {
            ("DownloadByteBuffer", () => backend.DownloadByteBuffer(bytes, N)),
            ("UploadByteBuffer", () => backend.UploadByteBuffer(bytes, new byte[N])),
            ("DownloadBytes", () => backend.DownloadBytes(bytes, N)),
            ("UploadBytes", () => backend.UploadBytes(bytes, new byte[N])),
        };
        foreach (var (name, call) in calls)
        {
            backend.Synchronize();
            long before = backend.HostTransfersDuringCapture;
            UnderCaptureDepth(call);
            backend.Synchronize();
            Assert.True(backend.HostTransfersDuringCapture == before + 1,
                $"{name} counted {backend.HostTransfersDuringCapture - before} transfers, expected 1");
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

    [SkippableFact]
    public void A_backend_transfer_counts_under_a_direct_ptx_runtime_capture_depth()
    {
        using var backend = OpenBackendOrSkip();
        using var buffer = backend.AllocateBuffer(new float[N]);
        long before = backend.HostTransfersDuringCapture;
        UnderRuntimeCaptureDepth(() => backend.DownloadBuffer(buffer, new float[N]));
        Assert.True(backend.HostTransfersDuringCapture > before, "a backend download did not count under a runtime capture");
    }

    [SkippableFact]
    public void Direct_ptx_runtime_transfers_count_under_every_capture_tracker()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA driver or NVRTC is unavailable.");
        using var runtime = new DirectPtxRuntime();
        using var buffer = runtime.AllocateBytes((nuint)(N * sizeof(float)));
        var host = new float[N];
        var calls = new List<(string Name, Action Call)>
        {
            ("AllocateBytes", () => runtime.AllocateBytes((nuint)(N * sizeof(float))).Dispose()),
            ("Upload", () => buffer.Upload<float>(host)),
            ("Download", () => buffer.Download<float>(host)),
        };
        foreach (var (name, call) in calls)
        {
            long before = runtime.HostTransfersDuringCapture;
            call();
            Assert.True(runtime.HostTransfersDuringCapture == before, $"{name} counted outside a capture");
            UnderCaptureDepth(call);
            Assert.True(runtime.HostTransfersDuringCapture == before + 1, $"{name} did not count under a backend capture depth");
            UnderRuntimeCaptureDepth(call);
            Assert.True(runtime.HostTransfersDuringCapture == before + 2, $"{name} did not count under a runtime capture depth");
        }
        // Under the runtime's own stream capture the synchronous transfer counts (and aborts the capture).
        long beforeCapture = runtime.HostTransfersDuringCapture;
        Assert.ThrowsAny<Exception>(() => runtime.CaptureGraph(() => buffer.Upload<float>(host)).Dispose());
        Assert.True(runtime.HostTransfersDuringCapture > beforeCapture, "Upload did not count under the runtime's stream capture");
        buffer.Upload<float>(host);   // the runtime still works after the aborted capture
    }

    [SkippableFact]
    public void A_backend_reports_its_direct_ptx_runtime_transfers()
    {
        using var backend = OpenBackendOrSkip();
        var runtime = backend.GetDirectPtxRuntime();
        long before = backend.HostTransfersDuringCapture;
        UnderCaptureDepth(() => runtime.AllocateBytes(16).Dispose());
        Assert.True(backend.HostTransfersDuringCapture > before, "the backend did not report its runtime's transfer");
    }

    [SkippableFact]
    public void Sparse_backend_raw_copies_count_under_a_capture_depth()
    {
        Skip.IfNot(CudaSparseBackend.IsAvailable, "CUDA driver or NVRTC is unavailable.");
        int[] rowPtr = { 0, 1, 2 };
        int[] colIdx = { 0, 1 };
        double[] values = { 1.0, 2.0 };
        double[] b = { 1.0, 2.0, 3.0, 4.0 };
        var expected = CudaSparseBackend.SpMM(rowPtr, colIdx, values, b, rows: 2, cols: 2, n: 2);   // creates the shared backend
        long outside = CudaSparseBackend.HostTransfersDuringCapture;
        CudaSparseBackend.SpMM(rowPtr, colIdx, values, b, rows: 2, cols: 2, n: 2);
        Assert.Equal(outside, CudaSparseBackend.HostTransfersDuringCapture);
        long asyncAllocated = AsyncAlloc(CudaSparseBackendSharedBackend()) ? 0 : 5;   // five synchronous byte-buffer allocations
        double[]? result = null;
        UnderCaptureDepth(() => result = CudaSparseBackend.SpMM(rowPtr, colIdx, values, b, rows: 2, cols: 2, n: 2));
        // Four raw uploads (values, b, rowPtr, colIdx) and one raw download.
        Assert.Equal(outside + 5 + asyncAllocated, CudaSparseBackend.HostTransfersDuringCapture);
        Assert.Equal(expected, result);
    }

    private static CudaBackend CudaSparseBackendSharedBackend() =>
        (CudaBackend)(typeof(CudaSparseBackend).GetField("_sharedBackend", BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("CudaSparseBackend._sharedBackend not found.")).GetValue(null)!;

    private static bool AsyncAlloc(CudaBackend backend) =>
        (bool)(typeof(CudaBackend).GetField("_asyncAlloc", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("CudaBackend._asyncAlloc not found.")).GetValue(backend)!;

    /// <summary>The graph probe runs only from the constructor, so this backend's own capture cannot be open; another
    /// capture on the thread can, and the probe's two synchronous allocations then count.</summary>
    [SkippableFact]
    public void The_graph_probe_allocations_count_under_a_capture_depth()
    {
        using var backend = OpenBackendOrSkip();
        var probe = typeof(CudaBackend).GetMethod("RunCudaGraphProbe", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("CudaBackend.RunCudaGraphProbe not found.");
        long before = backend.HostTransfersDuringCapture;
        probe.Invoke(backend, null);
        Assert.Equal(before, backend.HostTransfersDuringCapture);
        UnderCaptureDepth(() => probe.Invoke(backend, null));
        Assert.Equal(before + 2, backend.HostTransfersDuringCapture);
    }
    /// <summary>The raw driver wrappers every other caller reaches (cuRAND, NCCL, cuDNN workspaces, cuBLAS device memory,
    /// the semi-structured sparse dispatch): each counts on <see cref="CudaBackend.RawHostTransfersDuringCapture"/> under a
    /// capture depth, and none counts outside a capture.</summary>
    [SkippableFact]
    public unsafe void Raw_driver_wrappers_count_under_a_capture_depth_and_not_outside()
    {
        using var backend = OpenBackendOrSkip();
        backend.Synchronize();
        var host = new float[64];
        Assert.Equal(AiDotNet.Tensors.Engines.CudaResult.Success, CudaAccountedMemory.Alloc(out IntPtr dev, (ulong)(host.Length * sizeof(float))));
        try
        {
            fixed (float* h = host)
            {
                var hp = (IntPtr)h;
                ulong bytes = (ulong)(host.Length * sizeof(float));
                var calls = new (string Name, Action Call)[]
                {
                    ("CudaNativeBindings.cuMemcpyHtoD", () => CudaNativeBindings.cuMemcpyHtoD(dev, hp, bytes)),
                    ("CudaNativeBindings.cuMemcpyDtoH", () => CudaNativeBindings.cuMemcpyDtoH(hp, dev, bytes)),
                    ("CuBlasNative.cuMemcpyHtoD", () => AiDotNet.Tensors.Engines.CuBlasNative.cuMemcpyHtoD(dev, hp, bytes)),
                    ("CuBlasNative.cuMemcpyDtoH", () => AiDotNet.Tensors.Engines.CuBlasNative.cuMemcpyDtoH(hp, dev, bytes)),
                    ("CudaAccountedMemory.Alloc", () =>
                    {
                        if (CudaAccountedMemory.Alloc(out IntPtr extra, 256) == AiDotNet.Tensors.Engines.CudaResult.Success)
                            CudaAccountedMemory.Free(extra);
                    }),
                };
                foreach (var (name, call) in calls)
                {
                    long before = CudaBackend.RawHostTransfersDuringCapture;
                    long beforeThread = CudaBackend.RawHostTransfersDuringCaptureOnThisThread;
                    call();
                    Assert.True(CudaBackend.RawHostTransfersDuringCapture == before, $"{name} counted outside a capture");
                    Assert.True(CudaBackend.RawHostTransfersDuringCaptureOnThisThread == beforeThread, $"{name} counted outside a capture");
                }
                foreach (var (name, call) in calls)
                {
                    long before = CudaBackend.RawHostTransfersDuringCapture;
                    long beforeThread = CudaBackend.RawHostTransfersDuringCaptureOnThisThread;
                    UnderCaptureDepth(call);
                    Assert.True(CudaBackend.RawHostTransfersDuringCapture > before, $"{name} did not count under a capture depth");
                    Assert.True(CudaBackend.RawHostTransfersDuringCaptureOnThisThread > beforeThread,
                        $"{name} did not count on the capturing thread");
                }
            }
        }
        finally
        {
            backend.Synchronize();
            CudaAccountedMemory.Free(dev);
        }
    }
}
