#nullable enable
#if NETCOREAPP
using System;
using System.Collections.Generic;
using System.Reflection;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

internal interface IFullMockGpuBackend : IDirectGpuBackend, IGpuBufferViews, IMoeKernelBackend, IGroupedGemmBackend
{
}

internal sealed class TestDeviceBuffer : IGpuBuffer
{
    private static int s_nextHandle;

    private readonly TestMockGpuState _state;
    private IntPtr _handle;
    private int _disposed;

    public float[] BackingData { get; }
    public int ElementOffset { get; }
    public int Size { get; }
    public long SizeInBytes => (long)Size * sizeof(float);
    public GpuElementType ElementType => GpuElementType.Float32;
    public bool OwnsAllocation { get; }
    public IntPtr Handle => _handle;
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    public TestDeviceBuffer(TestMockGpuState state, float[] backingData, int elementOffset, int size, bool ownsAllocation)
    {
        _state = state;
        BackingData = backingData;
        ElementOffset = elementOffset;
        Size = size;
        OwnsAllocation = ownsAllocation;
        _handle = new IntPtr(Interlocked.Increment(ref s_nextHandle));
        if (ownsAllocation)
        {
            Interlocked.Increment(ref _state.LiveOwnedBuffers);
        }
    }

    public Span<float> Span => BackingData.AsSpan(ElementOffset, Size);

    public void EnsureLive()
    {
        if (IsDisposed || _handle == IntPtr.Zero)
        {
            throw new ObjectDisposedException(nameof(TestDeviceBuffer), "Attempted to use a disposed GPU buffer.");
        }
    }

    ~TestDeviceBuffer()
    {
        Dispose();
    }

    public void Dispose()
    {
        GC.SuppressFinalize(this);
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _handle = IntPtr.Zero;
        if (OwnsAllocation)
        {
            Interlocked.Decrement(ref _state.LiveOwnedBuffers);
            Interlocked.Increment(ref _state.DisposedOwnedBuffers);
        }
    }
}

internal sealed class TestMockGpuState
{
    public bool ViewsAreFreeAtAnyOffset { get; set; } = true;
    public int AlignmentBytesWhenNotFree { get; set; } = 256;
    public long GlobalMemoryBytes { get; set; } = 8L * 1024 * 1024 * 1024;
    public long MaxBufferAllocBytes { get; set; } = 2L * 1024 * 1024 * 1024;

    public int FloatHostUploadCount;
    public int IntHostUploadCount;
    public int DeviceEmptyAllocCount;
    public int UploadInPlaceCount;
    public int DownloadCount;
    public int CopyCallCount;
    public int CreateViewCallCount;
    public int CreateViewSuccessCount;
    public int LiveOwnedBuffers;
    public int DisposedOwnedBuffers;
    public readonly List<int> FloatUploadSizes = new();

    public void ResetCounters()
    {
        FloatHostUploadCount = 0;
        IntHostUploadCount = 0;
        DeviceEmptyAllocCount = 0;
        UploadInPlaceCount = 0;
        DownloadCount = 0;
        CopyCallCount = 0;
        CreateViewCallCount = 0;
        CreateViewSuccessCount = 0;
        FloatUploadSizes.Clear();
    }
}

public class TestBufferViewsMockBackend : DispatchProxy
{
    private TestMockGpuState? _state;

    internal static (DirectGpuTensorEngine Engine, IDirectGpuBackend Backend, TestMockGpuState State) CreateEngine(
        bool viewsAreFreeAtAnyOffset = true)
    {
        var state = new TestMockGpuState { ViewsAreFreeAtAnyOffset = viewsAreFreeAtAnyOffset };
        var proxyObj = Create<IFullMockGpuBackend, TestBufferViewsMockBackend>();
        if (proxyObj is not TestBufferViewsMockBackend typedProxy || proxyObj is not IDirectGpuBackend backend)
        {
            throw new InvalidOperationException("Failed to create DispatchProxy for IFullMockGpuBackend.");
        }
        typedProxy._state = state;
        var directGpu = new DirectGpuEngine(backend, borrowsBackend: true);
        var engine = new DirectGpuTensorEngine(directGpu);
        return (engine, backend, state);
    }

    private static TestDeviceBuffer RequireBuffer(object? arg)
    {
        if (arg is not TestDeviceBuffer buf)
            throw new ArgumentException("Expected TestDeviceBuffer.");
        buf.EnsureLive();
        return buf;
    }

    private static TestDeviceBuffer? OptionalBuffer(object? arg)
    {
        if (arg is null) return null;
        return RequireBuffer(arg);
    }

    protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
    {
        if (targetMethod is null) throw new ArgumentNullException(nameof(targetMethod));
        var state = _state ?? throw new InvalidOperationException("Mock state not initialized.");
        var callArgs = args ?? Array.Empty<object?>();

        switch (targetMethod.Name)
        {
            case "get_IsAvailable": return true;
            case "get_BackendName": return state.ViewsAreFreeAtAnyOffset ? "CUDA" : "Vulkan";
            case "get_DeviceType": return state.ViewsAreFreeAtAnyOffset ? TensorDevice.CUDA : TensorDevice.Vulkan;
            case "get_DeviceName": return "TestMockGpu";
            case "get_DeviceVendor": return "TestVendor";
            case "get_ComputeUnits": return 16;
            case "get_GlobalMemoryBytes": return state.GlobalMemoryBytes;
            case "get_LocalMemoryBytes": return 49152L;
            case "get_MaxBufferAllocBytes": return state.MaxBufferAllocBytes;
            case "get_TheoreticalGflops": return 1000.0;
            case "SupportsElementType":
                return callArgs.Length > 0 && callArgs[0] is GpuElementType.Float32;
            case "Synchronize":
            case "Dispose":
                return null;

            // IGpuBufferViews
            case "get_ViewsAreFreeAtAnyOffset":
                return state.ViewsAreFreeAtAnyOffset;
            case "TryCreateView":
            {
                Interlocked.Increment(ref state.CreateViewCallCount);
                var src = RequireBuffer(callArgs[0]);
                int elemOffset = (int)(callArgs[1] ?? 0);
                int elemCount = (int)(callArgs[2] ?? 0);
                if (elemOffset < 0 || elemCount < 0 || elemOffset + elemCount > src.Size)
                    return null;
                int totalElemOffset = src.ElementOffset + elemOffset;
                if (!state.ViewsAreFreeAtAnyOffset)
                {
                    long byteOffset = (long)totalElemOffset * sizeof(float);
                    if (byteOffset % state.AlignmentBytesWhenNotFree != 0)
                        return null;
                }
                Interlocked.Increment(ref state.CreateViewSuccessCount);
                return new TestDeviceBuffer(state, src.BackingData, totalElemOffset, elemCount, ownsAllocation: false);
            }

            // Allocations & transfers
            case "AllocateBuffer" when callArgs.Length == 1 && callArgs[0] is float[] hostArr:
            {
                Interlocked.Increment(ref state.FloatHostUploadCount);
                lock (state.FloatUploadSizes) state.FloatUploadSizes.Add(hostArr.Length);
                var copy = new float[hostArr.Length];
                Array.Copy(hostArr, copy, hostArr.Length);
                return new TestDeviceBuffer(state, copy, 0, copy.Length, ownsAllocation: true);
            }
            case "AllocateBuffer" when callArgs.Length == 1 && callArgs[0] is int allocLen:
            {
                Interlocked.Increment(ref state.DeviceEmptyAllocCount);
                return new TestDeviceBuffer(state, new float[allocLen], 0, allocLen, ownsAllocation: true);
            }
            case "AllocateBuffer" when callArgs.Length == 2 && callArgs[0] is int typedLen:
            {
                Interlocked.Increment(ref state.DeviceEmptyAllocCount);
                return new TestDeviceBuffer(state, new float[typedLen], 0, typedLen, ownsAllocation: true);
            }
            case "AllocateIntBuffer" when callArgs.Length == 1 && callArgs[0] is int intLen:
            {
                Interlocked.Increment(ref state.DeviceEmptyAllocCount);
                return new TestDeviceBuffer(state, new float[intLen], 0, intLen, ownsAllocation: true);
            }
            case "AllocateIntBuffer" when callArgs.Length == 1 && callArgs[0] is int[] intArr:
            {
                Interlocked.Increment(ref state.IntHostUploadCount);
                var encoded = new float[intArr.Length];
                for (int i = 0; i < intArr.Length; i++)
                    encoded[i] = BitConverter.Int32BitsToSingle(intArr[i]);
                return new TestDeviceBuffer(state, encoded, 0, encoded.Length, ownsAllocation: true);
            }
            case "AllocateByteBuffer" when callArgs.Length == 1 && callArgs[0] is int byteLen:
            {
                Interlocked.Increment(ref state.DeviceEmptyAllocCount);
                int floatLen = Math.Max(1, (byteLen + sizeof(float) - 1) / sizeof(float));
                return new TestDeviceBuffer(state, new float[floatLen], 0, floatLen, ownsAllocation: true);
            }
            case "UploadBufferInPlace":
            {
                Interlocked.Increment(ref state.UploadInPlaceCount);
                var srcArr = (float[])(callArgs[0] ?? throw new ArgumentNullException());
                var dst = RequireBuffer(callArgs[1]);
                srcArr.AsSpan(0, Math.Min(srcArr.Length, dst.Size)).CopyTo(dst.Span);
                return null;
            }
            case "UploadIntBufferInPlace":
            {
                Interlocked.Increment(ref state.UploadInPlaceCount);
                var srcInts = (int[])(callArgs[0] ?? throw new ArgumentNullException());
                var dst = RequireBuffer(callArgs[1]);
                var dstSpan = dst.Span;
                for (int i = 0; i < srcInts.Length; i++)
                    dstSpan[i] = BitConverter.Int32BitsToSingle(srcInts[i]);
                return null;
            }
            case "DownloadBuffer" when callArgs.Length == 1:
            {
                Interlocked.Increment(ref state.DownloadCount);
                var src = RequireBuffer(callArgs[0]);
                return src.Span.ToArray();
            }
            case "DownloadBuffer" when callArgs.Length == 2:
            {
                Interlocked.Increment(ref state.DownloadCount);
                var src = RequireBuffer(callArgs[0]);
                var dstArr = (float[])(callArgs[1] ?? throw new ArgumentNullException());
                src.Span.CopyTo(dstArr.AsSpan(0, src.Size));
                return null;
            }
            case "Copy" when callArgs.Length == 3:
            {
                Interlocked.Increment(ref state.CopyCallCount);
                var src = RequireBuffer(callArgs[0]);
                var dst = RequireBuffer(callArgs[1]);
                int len = (int)(callArgs[2] ?? 0);
                src.Span.Slice(0, len).CopyTo(dst.Span.Slice(0, len));
                return null;
            }
            case "Copy" when callArgs.Length == 5:
            {
                Interlocked.Increment(ref state.CopyCallCount);
                var src = RequireBuffer(callArgs[0]);
                int srcOff = (int)(callArgs[1] ?? 0);
                var dst = RequireBuffer(callArgs[2]);
                int dstOff = (int)(callArgs[3] ?? 0);
                int len = (int)(callArgs[4] ?? 0);
                src.Span.Slice(srcOff, len).CopyTo(dst.Span.Slice(dstOff, len));
                return null;
            }
            case "Copy2DStrided":
            {
                Interlocked.Increment(ref state.CopyCallCount);
                var src = RequireBuffer(callArgs[0]);
                var dst = RequireBuffer(callArgs[1]);
                int numRows = (int)(callArgs[2] ?? 0);
                int srcCols = (int)(callArgs[3] ?? 0);
                int dstTotalCols = (int)(callArgs[4] ?? 0);
                int dstColOffset = (int)(callArgs[5] ?? 0);
                var sSpan = src.Span;
                var dSpan = dst.Span;
                for (int r = 0; r < numRows; r++)
                    sSpan.Slice(r * srcCols, srcCols).CopyTo(dSpan.Slice(r * dstTotalCols + dstColOffset, srcCols));
                return null;
            }
            case "Fill":
            {
                var dst = RequireBuffer(callArgs[0]);
                float val = (float)(callArgs[1] ?? 0f);
                int len = (int)(callArgs[2] ?? 0);
                dst.Span.Slice(0, len).Fill(val);
                return null;
            }

            // Elementwise & reductions
            case "Add":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                var c = RequireBuffer(callArgs[2]).Span;
                int len = (int)(callArgs[3] ?? 0);
                for (int i = 0; i < len; i++) c[i] = a[i] + b[i];
                return null;
            }
            case "AddScalar":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                float s = (float)(callArgs[2] ?? 0f);
                int len = (int)(callArgs[3] ?? 0);
                for (int i = 0; i < len; i++) b[i] = a[i] + s;
                return null;
            }
            case "Subtract":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                var c = RequireBuffer(callArgs[2]).Span;
                int len = (int)(callArgs[3] ?? 0);
                for (int i = 0; i < len; i++) c[i] = a[i] - b[i];
                return null;
            }
            case "Multiply":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                var c = RequireBuffer(callArgs[2]).Span;
                int len = (int)(callArgs[3] ?? 0);
                for (int i = 0; i < len; i++) c[i] = a[i] * b[i];
                return null;
            }
            case "Scale":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                float scalar = (float)(callArgs[2] ?? 0f);
                int len = (int)(callArgs[3] ?? 0);
                for (int i = 0; i < len; i++) b[i] = a[i] * scalar;
                return null;
            }
            case "Negate":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                int len = (int)(callArgs[2] ?? 0);
                for (int i = 0; i < len; i++) b[i] = -a[i];
                return null;
            }
            case "Tanh":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                int len = (int)(callArgs[2] ?? 0);
                for (int i = 0; i < len; i++) b[i] = MathF.Tanh(a[i]);
                return null;
            }
            case "TanhBackward":
            {
                var dy = RequireBuffer(callArgs[0]).Span;
                var x = RequireBuffer(callArgs[1]).Span;
                var dx = RequireBuffer(callArgs[2]).Span;
                int len = (int)(callArgs[3] ?? 0);
                for (int i = 0; i < len; i++)
                {
                    float t = MathF.Tanh(x[i]);
                    dx[i] = dy[i] * (1f - t * t);
                }
                return null;
            }
            case "Relu":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                int len = (int)(callArgs[2] ?? 0);
                for (int i = 0; i < len; i++) b[i] = a[i] > 0f ? a[i] : 0f;
                return null;
            }
            case "ReluBackward":
            {
                var dy = RequireBuffer(callArgs[0]).Span;
                var x = RequireBuffer(callArgs[1]).Span;
                var dx = RequireBuffer(callArgs[2]).Span;
                int len = (int)(callArgs[3] ?? 0);
                for (int i = 0; i < len; i++) dx[i] = x[i] > 0f ? dy[i] : 0f;
                return null;
            }
            case "Sum":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                int len = (int)(callArgs[1] ?? 0);
                float sum = 0f;
                for (int i = 0; i < len; i++) sum += a[i];
                return sum;
            }
            case "SumAxis":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                int outer = (int)(callArgs[2] ?? 0);
                int reduce = (int)(callArgs[3] ?? 0);
                for (int o = 0; o < outer; o++)
                {
                    float acc = 0f;
                    int baseIdx = o * reduce;
                    for (int r = 0; r < reduce; r++) acc += a[baseIdx + r];
                    b[o] = acc;
                }
                return null;
            }
            case "ReduceSumBackward":
            {
                var gradOut = RequireBuffer(callArgs[0]).Span;
                var gradIn = RequireBuffer(callArgs[1]).Span;
                int outer = (int)(callArgs[2] ?? 0);
                int reduce = (int)(callArgs[3] ?? 0);
                for (int o = 0; o < outer; o++)
                {
                    float g = gradOut[o];
                    int baseIdx = o * reduce;
                    for (int r = 0; r < reduce; r++) gradIn[baseIdx + r] = g;
                }
                return null;
            }
            case "OuterProduct":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                var c = RequireBuffer(callArgs[2]).Span;
                int m = (int)(callArgs[3] ?? 0);
                int n = (int)(callArgs[4] ?? 0);
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++)
                        c[i * n + j] = a[i] * b[j];
                return null;
            }
            case "BiasAdd":
            {
                var src = RequireBuffer(callArgs[0]).Span;
                var bias = RequireBuffer(callArgs[1]).Span;
                var dst = RequireBuffer(callArgs[2]).Span;
                int rows = (int)(callArgs[3] ?? 0);
                int cols = (int)(callArgs[4] ?? 0);
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < cols; c++)
                        dst[r * cols + c] = src[r * cols + c] + bias[c];
                return null;
            }

            // Matrix ops
            case "Transpose":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                int rows = (int)(callArgs[2] ?? 0);
                int cols = (int)(callArgs[3] ?? 0);
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < cols; c++)
                        b[c * rows + r] = a[r * cols + c];
                return null;
            }
            case "BatchedTranspose":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                int batch = (int)(callArgs[2] ?? 0);
                int rows = (int)(callArgs[3] ?? 0);
                int cols = (int)(callArgs[4] ?? 0);
                int stride = rows * cols;
                for (int bi = 0; bi < batch; bi++)
                {
                    int off = bi * stride;
                    for (int r = 0; r < rows; r++)
                        for (int c = 0; c < cols; c++)
                            b[off + c * rows + r] = a[off + r * cols + c];
                }
                return null;
            }
            case "Gemm":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                var c = RequireBuffer(callArgs[2]).Span;
                int m = (int)(callArgs[3] ?? 0);
                int n = (int)(callArgs[4] ?? 0);
                int k = (int)(callArgs[5] ?? 0);
                float alpha = callArgs.Length > 6 && callArgs[6] is float al ? al : 1f;
                float beta = callArgs.Length > 7 && callArgs[7] is float be ? be : 0f;
                RunGemm(a, b, c, m, n, k, transA: false, transB: false, alpha, beta);
                return null;
            }
            case "MatMulTransposed":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                var c = RequireBuffer(callArgs[2]).Span;
                int m = (int)(callArgs[3] ?? 0);
                int n = (int)(callArgs[4] ?? 0);
                int k = (int)(callArgs[5] ?? 0);
                float alpha = callArgs.Length > 6 && callArgs[6] is float al ? al : 1f;
                float beta = callArgs.Length > 7 && callArgs[7] is float be ? be : 0f;
                RunGemm(a, b, c, m, n, k, transA: false, transB: true, alpha, beta);
                return null;
            }
            case "BatchedGemm":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                var c = RequireBuffer(callArgs[2]).Span;
                int m = (int)(callArgs[3] ?? 0);
                int n = (int)(callArgs[4] ?? 0);
                int k = (int)(callArgs[5] ?? 0);
                int batchCount = (int)(callArgs[6] ?? 0);
                float alpha = callArgs.Length > 7 && callArgs[7] is float al ? al : 1f;
                float beta = callArgs.Length > 8 && callArgs[8] is float be ? be : 0f;
                for (int bi = 0; bi < batchCount; bi++)
                {
                    RunGemm(
                        a.Slice(bi * m * k, m * k),
                        b.Slice(bi * k * n, k * n),
                        c.Slice(bi * m * n, m * n),
                        m, n, k, transA: false, transB: false, alpha, beta);
                }
                return null;
            }

            // Conv1D / Conv3D / RMSNorm / Embedding / FusedLinearReLU
            case "Conv1D":
            {
                var input = RequireBuffer(callArgs[0]).Span;
                var kernel = RequireBuffer(callArgs[1]).Span;
                var output = RequireBuffer(callArgs[2]).Span;
                int batch = (int)(callArgs[3] ?? 0);
                int inCh = (int)(callArgs[4] ?? 0);
                int inLen = (int)(callArgs[5] ?? 0);
                int outCh = (int)(callArgs[6] ?? 0);
                int outLen = (int)(callArgs[7] ?? 0);
                int kLen = (int)(callArgs[8] ?? 0);
                int stride = (int)(callArgs[9] ?? 1);
                int pad = (int)(callArgs[10] ?? 0);
                int dil = (int)(callArgs[11] ?? 1);
                for (int b = 0; b < batch; b++)
                    for (int oc = 0; oc < outCh; oc++)
                        for (int ox = 0; ox < outLen; ox++)
                        {
                            float acc = 0f;
                            for (int ic = 0; ic < inCh; ic++)
                                for (int kx = 0; kx < kLen; kx++)
                                {
                                    int ix = ox * stride - pad + kx * dil;
                                    if ((uint)ix < (uint)inLen)
                                        acc += input[(b * inCh + ic) * inLen + ix] * kernel[(oc * inCh + ic) * kLen + kx];
                                }
                            output[(b * outCh + oc) * outLen + ox] = acc;
                        }
                return null;
            }
            case "Conv3D":
            {
                var input = RequireBuffer(callArgs[0]).Span;
                var kernel = RequireBuffer(callArgs[1]).Span;
                var output = RequireBuffer(callArgs[2]).Span;
                int batch = (int)(callArgs[3] ?? 0);
                int inCh = (int)(callArgs[4] ?? 0);
                int inD = (int)(callArgs[5] ?? 0), inH = (int)(callArgs[6] ?? 0), inW = (int)(callArgs[7] ?? 0);
                int outCh = (int)(callArgs[8] ?? 0);
                int outD = (int)(callArgs[9] ?? 0), outH = (int)(callArgs[10] ?? 0), outW = (int)(callArgs[11] ?? 0);
                int kD = (int)(callArgs[12] ?? 0), kH = (int)(callArgs[13] ?? 0), kW = (int)(callArgs[14] ?? 0);
                int sD = (int)(callArgs[15] ?? 1), sH = (int)(callArgs[16] ?? 1), sW = (int)(callArgs[17] ?? 1);
                int pD = (int)(callArgs[18] ?? 0), pH = (int)(callArgs[19] ?? 0), pW = (int)(callArgs[20] ?? 0);
                int dD = (int)(callArgs[21] ?? 1), dH = (int)(callArgs[22] ?? 1), dW = (int)(callArgs[23] ?? 1);
                for (int b = 0; b < batch; b++)
                    for (int oc = 0; oc < outCh; oc++)
                        for (int od = 0; od < outD; od++)
                            for (int oh = 0; oh < outH; oh++)
                                for (int ow = 0; ow < outW; ow++)
                                {
                                    float acc = 0f;
                                    for (int ic = 0; ic < inCh; ic++)
                                        for (int kd = 0; kd < kD; kd++)
                                            for (int kh = 0; kh < kH; kh++)
                                                for (int kw = 0; kw < kW; kw++)
                                                {
                                                    int id = od * sD - pD + kd * dD;
                                                    int ih = oh * sH - pH + kh * dH;
                                                    int iw = ow * sW - pW + kw * dW;
                                                    if ((uint)id < (uint)inD && (uint)ih < (uint)inH && (uint)iw < (uint)inW)
                                                    {
                                                        int inIdx = (((b * inCh + ic) * inD + id) * inH + ih) * inW + iw;
                                                        int kIdx = (((oc * inCh + ic) * kD + kd) * kH + kh) * kW + kw;
                                                        acc += input[inIdx] * kernel[kIdx];
                                                    }
                                                }
                                    output[(((b * outCh + oc) * outD + od) * outH + oh) * outW + ow] = acc;
                                }
                return null;
            }
            case "RmsNorm":
            {
                var input = RequireBuffer(callArgs[0]).Span;
                var output = RequireBuffer(callArgs[1]).Span;
                var gamma = RequireBuffer(callArgs[2]).Span;
                var saveRms = RequireBuffer(callArgs[3]).Span;
                int batchSize = (int)(callArgs[4] ?? 0);
                int normSize = (int)(callArgs[5] ?? 0);
                float eps = (float)(callArgs[6] ?? 1e-5f);
                for (int r = 0; r < batchSize; r++)
                {
                    float sq = 0f;
                    int off = r * normSize;
                    for (int c = 0; c < normSize; c++) sq += input[off + c] * input[off + c];
                    float rms = MathF.Sqrt(sq / normSize + eps);
                    saveRms[r] = rms;
                    float inv = 1f / rms;
                    for (int c = 0; c < normSize; c++) output[off + c] = input[off + c] * inv * gamma[c];
                }
                return null;
            }
            case "Embedding":
            {
                var idxBuf = RequireBuffer(callArgs[0]).Span;
                var table = RequireBuffer(callArgs[1]).Span;
                var output = RequireBuffer(callArgs[2]).Span;
                int numIndices = (int)(callArgs[3] ?? 0);
                int embDim = (int)(callArgs[4] ?? 0);
                for (int i = 0; i < numIndices; i++)
                {
                    int tokenId = BitConverter.SingleToInt32Bits(idxBuf[i]);
                    table.Slice(tokenId * embDim, embDim).CopyTo(output.Slice(i * embDim, embDim));
                }
                return null;
            }
            case "FusedLinearReLU":
            {
                var input = RequireBuffer(callArgs[0]).Span;
                var weight = RequireBuffer(callArgs[1]).Span;
                var bias = OptionalBuffer(callArgs[2]);
                var output = RequireBuffer(callArgs[3]).Span;
                int batch = (int)(callArgs[4] ?? 0);
                int inFeat = (int)(callArgs[5] ?? 0);
                int outFeat = (int)(callArgs[6] ?? 0);
                RunGemm(input, weight, output, batch, outFeat, inFeat, transA: false, transB: false, 1f, 0f);
                for (int r = 0; r < batch; r++)
                    for (int c = 0; c < outFeat; c++)
                    {
                        float v = output[r * outFeat + c] + (bias is not null ? bias.Span[c] : 0f);
                        output[r * outFeat + c] = v > 0f ? v : 0f;
                    }
                return null;
            }

            // IGroupedGemmBackend
            case "TryGroupedRowsGemm":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var b = RequireBuffer(callArgs[1]).Span;
                var y = RequireBuffer(callArgs[2]).Span;
                var ends = (int[])(callArgs[3] ?? Array.Empty<int>());
                int m = (int)(callArgs[4] ?? 0);
                int n = (int)(callArgs[5] ?? 0);
                int k = (int)(callArgs[6] ?? 0);
                bool transposeB = (bool)(callArgs[7] ?? false);
                var bias = OptionalBuffer(callArgs[8]);
                bool biasPerGroup = (bool)(callArgs[9] ?? false);
                y.Slice(0, m * n).Clear();
                int start = 0;
                for (int g = 0; g < ends.Length; g++)
                {
                    int end = ends[g];
                    int rows = end - start;
                    if (rows > 0)
                    {
                        var bGroup = b.Slice(g * k * n, k * n);
                        RunGemm(a.Slice(start * k, rows * k), bGroup, y.Slice(start * n, rows * n),
                            rows, n, k, transA: false, transB: transposeB, 1f, 0f);
                        if (bias is not null)
                        {
                            var bSpan = biasPerGroup ? bias.Span.Slice(g * n, n) : bias.Span.Slice(0, n);
                            for (int r = 0; r < rows; r++)
                                for (int c = 0; c < n; c++)
                                    y[(start + r) * n + c] += bSpan[c];
                        }
                    }
                    start = end;
                }
                return true;
            }
            case "TryGroupedRowsWeightGrad":
            {
                var a = RequireBuffer(callArgs[0]).Span;
                var c = RequireBuffer(callArgs[1]).Span;
                var w = RequireBuffer(callArgs[2]).Span;
                var ends = (int[])(callArgs[3] ?? Array.Empty<int>());
                int m = (int)(callArgs[4] ?? 0);
                int k = (int)(callArgs[5] ?? 0);
                int n = (int)(callArgs[6] ?? 0);
                _ = m;
                w.Slice(0, ends.Length * k * n).Clear();
                int start = 0;
                for (int g = 0; g < ends.Length; g++)
                {
                    int end = ends[g];
                    int rows = end - start;
                    if (rows > 0)
                    {
                        RunGemm(a.Slice(start * k, rows * k), c.Slice(start * n, rows * n), w.Slice(g * k * n, k * n),
                            k, n, rows, transA: true, transB: false, 1f, 0f);
                    }
                    start = end;
                }
                return true;
            }

            // IMoeKernelBackend
            case "get_MoeKernelsReady":
                return true;
            case "get_MoeTensorCoreGemm":
                return false; // ExecuteMoeKernel implements the standard GEMM kernels.
            case "get_MoeBf16WeightGemm":
                return false; // ExecuteMoeKernel reads fp32 expert weights only.
            case "LaunchMoeKernel":
            {
                string kernelName = (string)(callArgs[0] ?? string.Empty);
                var bufs = (IGpuBuffer[])(callArgs[2] ?? Array.Empty<IGpuBuffer>());
                var ints = (int[])(callArgs[3] ?? Array.Empty<int>());
                ExecuteMoeKernel(kernelName, bufs, ints);
                return null;
            }
            case "TryLaunchMoeGemm":
                return false; // No backend-specific GEMMs: the portable kernels run through LaunchMoeKernel.
        }

        throw new NotSupportedException($"TestBufferViewsMockBackend does not implement {targetMethod.Name}.");
    }

    private static void RunGemm(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m,
        int n,
        int k,
        bool transA,
        bool transB,
        float alpha,
        float beta)
    {
        for (int row = 0; row < m; row++)
        {
            for (int col = 0; col < n; col++)
            {
                float acc = 0f;
                for (int p = 0; p < k; p++)
                {
                    float av = transA ? a[p * m + row] : a[row * k + p];
                    float bv = transB ? b[col * k + p] : b[p * n + col];
                    acc += av * bv;
                }
                c[row * n + col] = beta == 0f ? alpha * acc : alpha * acc + beta * c[row * n + col];
            }
        }
    }

    private static void ExecuteMoeKernel(string kernelName, IGpuBuffer[] bufs, int[] ints)
    {
        // Minimal exact CPU implementation of PortableMoe's kernel stages on TestDeviceBuffer spans.
        if (kernelName == MoeKernelTemplate.Route)
        {
            // bufs: [scores, biasOrScores, ids, gates, ssum]; ints: [n, g, k, hasBias, baseOffset]
            var scores = RequireBuffer(bufs[0]).Span;
            var bias = RequireBuffer(bufs[1]).Span;
            var ids = RequireBuffer(bufs[2]).Span;
            var gates = RequireBuffer(bufs[3]).Span;
            var ssum = RequireBuffer(bufs[4]).Span;
            int n = ints[0], g = ints[1], k = ints[2], hasBias = ints[3];
            for (int tok = 0; tok < n; tok++)
            {
                float maxLogit = float.NegativeInfinity;
                for (int e = 0; e < g; e++)
                    maxLogit = Math.Max(maxLogit, scores[tok * g + e]);
                float sumExp = 0f;
                var probs = new float[g];
                for (int e = 0; e < g; e++)
                {
                    probs[e] = MathF.Exp(scores[tok * g + e] - maxLogit);
                    sumExp += probs[e];
                }
                ssum[tok] = sumExp;
                for (int e = 0; e < g; e++) probs[e] /= sumExp;

                var chosen = new bool[g];
                float gateSum = 0f;
                for (int slot = 0; slot < k; slot++)
                {
                    int bestE = 0;
                    float bestScore = float.NegativeInfinity;
                    for (int e = 0; e < g; e++)
                    {
                        if (chosen[e]) continue;
                        float sVal = probs[e] + (hasBias != 0 ? bias[e] : 0f);
                        if (sVal > bestScore) { bestScore = sVal; bestE = e; }
                    }
                    chosen[bestE] = true;
                    ids[tok * k + slot] = bestE;
                    gates[tok * k + slot] = probs[bestE];
                    gateSum += probs[bestE];
                }
                if (gateSum > 0f)
                {
                    for (int slot = 0; slot < k; slot++) gates[tok * k + slot] /= gateSum;
                }
            }
        }
        else if (kernelName == MoeKernelTemplate.Sort)
        {
            // bufs: [ids, perm, pos, ends, loads]; ints: [nk, g, b, sps, slotStart, slotEnd, phase, firstGroup]
            var ids = RequireBuffer(bufs[0]).Span;
            var perm = RequireBuffer(bufs[1]).Span;
            var pos = RequireBuffer(bufs[2]).Span;
            var ends = RequireBuffer(bufs[3]).Span;
            var loads = RequireBuffer(bufs[4]).Span;
            int nk = ints[0], g = ints[1], b = ints[2], sps = ints[3];
            loads.Slice(0, b * g).Clear();
            int cursor = 0;
            for (int e = 0; e < g; e++)
            {
                for (int slot = 0; slot < nk; slot++)
                {
                    if ((int)ids[slot] == e)
                    {
                        perm[cursor] = slot;
                        pos[slot] = cursor;
                        int seq = sps > 0 ? slot / sps : 0;
                        if ((uint)seq < (uint)b) loads[seq * g + e] += 1f;
                        cursor++;
                    }
                }
                ends[e] = cursor;
            }
        }
        else if (kernelName == MoeKernelTemplate.Up)
        {
            // bufs: [x, perm, w1, w3, ends, h13]; ints: [nk, 2*f, d, g, tilesN, tileBase, k, f]
            var x = RequireBuffer(bufs[0]).Span;
            var perm = RequireBuffer(bufs[1]).Span;
            var w1 = RequireBuffer(bufs[2]).Span;
            var w3 = RequireBuffer(bufs[3]).Span;
            var ends = RequireBuffer(bufs[4]).Span;
            var h13 = RequireBuffer(bufs[5]).Span;
            int d = ints[2], g = ints[3], k = ints[6], f = ints[7];
            int start = 0;
            for (int e = 0; e < g; e++)
            {
                int end = (int)ends[e];
                for (int r = start; r < end; r++)
                {
                    int tok = (int)perm[r] / k;
                    for (int col = 0; col < f; col++)
                    {
                        float u1 = 0f, u3 = 0f;
                        for (int p = 0; p < d; p++)
                        {
                            float xv = x[tok * d + p];
                            u1 += xv * w1[(e * d + p) * f + col];
                            u3 += xv * w3[(e * d + p) * f + col];
                        }
                        h13[r * 2 * f + col] = u1;
                        h13[r * 2 * f + f + col] = u3;
                    }
                }
                start = end;
            }
        }
        else if (kernelName == MoeKernelTemplate.Down)
        {
            // bufs: [h13, w2, ends, o]; ints: [nk, d, f, g, tilesN, tileBase, k, f]
            var h13 = RequireBuffer(bufs[0]).Span;
            var w2 = RequireBuffer(bufs[1]).Span;
            var ends = RequireBuffer(bufs[2]).Span;
            var o = RequireBuffer(bufs[3]).Span;
            int d = ints[1], f = ints[2], g = ints[3];
            int start = 0;
            for (int e = 0; e < g; e++)
            {
                int end = (int)ends[e];
                for (int r = start; r < end; r++)
                {
                    for (int col = 0; col < d; col++)
                    {
                        float acc = 0f;
                        for (int p = 0; p < f; p++)
                        {
                            float u1 = h13[r * 2 * f + p];
                            float u3 = h13[r * 2 * f + f + p];
                            float swiglu = (u1 / (1f + MathF.Exp(-u1))) * u3;
                            acc += swiglu * w2[(e * f + p) * d + col];
                        }
                        o[r * d + col] = acc;
                    }
                }
                start = end;
            }
        }
        else if (kernelName == MoeKernelTemplate.Combine)
        {
            // bufs: [src, pos, gates, dst]; ints: [n, d, k, weighted, baseOffset]
            var src = RequireBuffer(bufs[0]).Span;
            var pos = RequireBuffer(bufs[1]).Span;
            var gates = RequireBuffer(bufs[2]).Span;
            var dst = RequireBuffer(bufs[3]).Span;
            int n = ints[0], d = ints[1], k = ints[2], weighted = ints[3];
            for (int tok = 0; tok < n; tok++)
            {
                for (int col = 0; col < d; col++)
                {
                    float acc = 0f;
                    for (int slot = 0; slot < k; slot++)
                    {
                        int r = (int)pos[tok * k + slot];
                        float w = weighted != 0 ? gates[tok * k + slot] : 1f;
                        acc += w * src[r * d + col];
                    }
                    dst[tok * d + col] = acc;
                }
            }
        }
        else if (kernelName == MoeKernelTemplate.DScores)
        {
            var o = RequireBuffer(bufs[0]).Span;
            var dy = RequireBuffer(bufs[1]).Span;
            var pos = RequireBuffer(bufs[2]).Span;
            var gates = RequireBuffer(bufs[3]).Span;
            var ids = RequireBuffer(bufs[5]).Span;
            var ds = RequireBuffer(bufs[6]).Span;
            int n = ints[0], d = ints[1], g = ints[2], k = ints[3];
            ds.Slice(0, n * g).Clear();
            for (int tok = 0; tok < n; tok++)
            {
                for (int slot = 0; slot < k; slot++)
                {
                    int r = (int)pos[tok * k + slot];
                    int e = (int)ids[tok * k + slot];
                    float dot = 0f;
                    for (int col = 0; col < d; col++) dot += o[r * d + col] * dy[tok * d + col];
                    ds[tok * g + e] += dot * gates[tok * k + slot];
                }
            }
        }
        else if (kernelName == MoeKernelTemplate.DAct)
        {
            var dy = RequireBuffer(bufs[0]).Span;
            var perm = RequireBuffer(bufs[1]).Span;
            var gates = RequireBuffer(bufs[2]).Span;
            var w2 = RequireBuffer(bufs[3]).Span;
            var ends = RequireBuffer(bufs[4]).Span;
            var h13 = RequireBuffer(bufs[5]).Span;
            var dh13 = RequireBuffer(bufs[6]).Span;
            int f = ints[1], d = ints[2], g = ints[3], k = ints[6];
            int start = 0;
            for (int e = 0; e < g; e++)
            {
                int end = (int)ends[e];
                for (int r = start; r < end; r++)
                {
                    int slotIdx = (int)perm[r];
                    int tok = slotIdx / k;
                    float gate = gates[slotIdx];
                    for (int p = 0; p < f; p++)
                    {
                        float dSwiglu = 0f;
                        for (int col = 0; col < d; col++)
                            dSwiglu += gate * dy[tok * d + col] * w2[(e * f + p) * d + col];
                        float u1 = h13[r * 2 * f + p];
                        float u3 = h13[r * 2 * f + f + p];
                        float sig = 1f / (1f + MathF.Exp(-u1));
                        float silu = u1 * sig;
                        float dSilu = sig * (1f + u1 * (1f - sig));
                        dh13[r * 2 * f + p] = dSwiglu * u3 * dSilu;
                        dh13[r * 2 * f + f + p] = dSwiglu * silu;
                    }
                }
                start = end;
            }
        }
        else if (kernelName == MoeKernelTemplate.DX)
        {
            var dh13 = RequireBuffer(bufs[0]).Span;
            var w1 = RequireBuffer(bufs[1]).Span;
            var w3 = RequireBuffer(bufs[2]).Span;
            var ends = RequireBuffer(bufs[3]).Span;
            var dxs = RequireBuffer(bufs[4]).Span;
            int d = ints[1], g = ints[3], f = ints[7];
            int start = 0;
            for (int e = 0; e < g; e++)
            {
                int end = (int)ends[e];
                for (int r = start; r < end; r++)
                {
                    for (int col = 0; col < d; col++)
                    {
                        float acc = 0f;
                        for (int p = 0; p < f; p++)
                        {
                            acc += dh13[r * 2 * f + p] * w1[(e * d + col) * f + p];
                            acc += dh13[r * 2 * f + f + p] * w3[(e * d + col) * f + p];
                        }
                        dxs[r * d + col] = acc;
                    }
                }
                start = end;
            }
        }
        else if (kernelName == MoeKernelTemplate.WUp)
        {
            var x = RequireBuffer(bufs[0]).Span;
            var perm = RequireBuffer(bufs[1]).Span;
            var dh13 = RequireBuffer(bufs[2]).Span;
            var ends = RequireBuffer(bufs[3]).Span;
            var dw1 = RequireBuffer(bufs[4]).Span;
            var dw3 = RequireBuffer(bufs[5]).Span;
            int d = ints[0], g = ints[2], k = ints[6], f = ints[7];
            dw1.Slice(0, g * d * f).Clear();
            dw3.Slice(0, g * d * f).Clear();
            int start = 0;
            for (int e = 0; e < g; e++)
            {
                int end = (int)ends[e];
                for (int r = start; r < end; r++)
                {
                    int tok = (int)perm[r] / k;
                    for (int row = 0; row < d; row++)
                    {
                        float xv = x[tok * d + row];
                        for (int col = 0; col < f; col++)
                        {
                            dw1[(e * d + row) * f + col] += xv * dh13[r * 2 * f + col];
                            dw3[(e * d + row) * f + col] += xv * dh13[r * 2 * f + f + col];
                        }
                    }
                }
                start = end;
            }
        }
        else if (kernelName == MoeKernelTemplate.WDown)
        {
            var h13 = RequireBuffer(bufs[0]).Span;
            var perm = RequireBuffer(bufs[1]).Span;
            var gates = RequireBuffer(bufs[2]).Span;
            var dy = RequireBuffer(bufs[3]).Span;
            var ends = RequireBuffer(bufs[4]).Span;
            var dw2 = RequireBuffer(bufs[5]).Span;
            int f = ints[0], d = ints[1], g = ints[2], k = ints[6];
            dw2.Slice(0, g * f * d).Clear();
            int start = 0;
            for (int e = 0; e < g; e++)
            {
                int end = (int)ends[e];
                for (int r = start; r < end; r++)
                {
                    int slotIdx = (int)perm[r];
                    int tok = slotIdx / k;
                    float gate = gates[slotIdx];
                    for (int row = 0; row < f; row++)
                    {
                        float u1 = h13[r * 2 * f + row];
                        float u3 = h13[r * 2 * f + f + row];
                        float swiglu = (u1 / (1f + MathF.Exp(-u1))) * u3;
                        for (int col = 0; col < d; col++)
                            dw2[(e * f + row) * d + col] += swiglu * gate * dy[tok * d + col];
                    }
                }
                start = end;
            }
        }
    }
}
#endif
