// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Issue #285 — DispatchProxy-based mock IDirectGpuBackend for chunker tests.
// Implements a tiny set of methods (the ones the chunker actually calls)
// and throws NotImplementedException for everything else. Sidesteps the
// 470-member interface surface that would require a hand-written stub.
//
// DispatchProxy is provided to net471 by the test project's
// System.Reflection.DispatchProxy reference so this mock compiles on every
// target framework the test project builds.
#nullable disable

using System;
using System.Collections.Generic;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>A backend surface with sub-buffer views, so <see cref="MockDirectGpuBackend"/> can stand in for one.</summary>
internal interface IMockBufferViewsBackend : IDirectGpuBackend, IGpuBufferViews
{
}

/// <summary>
/// Minimal IGpuBuffer wrapping a host float[] — the mock backend's
/// "device buffer" is just the array itself.
/// </summary>
internal sealed class MockGpuBuffer : IGpuBuffer
{
    public float[] Data { get; }
    public AiDotNet.Tensors.Engines.DirectGpu.GpuElementType ElementType => AiDotNet.Tensors.Engines.DirectGpu.GpuElementType.Float32;
    public int Size => Data.Length;
    public long SizeInBytes => (long)Data.Length * sizeof(float);
    public IntPtr Handle { get; }
    public int DisposeCount { get; private set; }

    public MockGpuBuffer(float[] data)
    {
        Data = data;
        // Use a synthetic handle (allocation counter) so distinct buffers
        // get distinct handles; tests don't dereference these pointers.
        Handle = (IntPtr)System.Threading.Interlocked.Increment(ref _handleCounter);
    }

    private static int _handleCounter;
    public void Dispose() => DisposeCount++;
}

/// <summary>
/// State shared between the mock backend and tests. Captures every
/// allocation request and configures the per-allocation cap that the
/// mock reports via <see cref="IGpuDevice.MaxBufferAllocBytes"/>.
/// </summary>
internal sealed class MockBackendState
{
    /// <summary>Backend members (by method name) that throw the given exception instead of running (#1165).</summary>
    public Dictionary<string, Exception> ThrowOnCall { get; } = new();
    public long MaxBufferAllocBytes { get; set; } = long.MaxValue;
    /// <summary>
    /// Total device memory — semantically separate from the per-allocation
    /// cap. Tests that care about the distinction (e.g. activation-cache
    /// sizing logic that uses VRAM, not per-allocation cap) can override
    /// this independently. Defaults to long.MaxValue — same as the cap —
    /// so existing tests don't have to set both.
    /// </summary>
    public long GlobalMemoryBytes { get; set; } = long.MaxValue;
    public string DeviceName { get; set; } = "MockDevice";
    public string DeviceVendor { get; set; } = "Mock";
    public List<int> AllocationSizes { get; } = new();
    public List<MockGpuBuffer> AllocatedBuffers { get; } = new();
    public int FailIntAllocationAt { get; set; }
    public int IntAllocationCalls { get; set; }
    public int DownloadBufferCalls { get; set; }
    public int UploadInPlaceCalls { get; set; }
    public int ClassifyFloatCalls { get; set; }
    public int FillCalls { get; set; }
    public int MultiplyCalls { get; set; }
    public int ScalarMinCalls { get; set; }
    public int UnaryOpCalls { get; set; }
    public int BinaryOpCalls { get; set; }
    public int TanhCalls { get; set; }
    public int EqualsCalls { get; set; }
    public int NotEqualsCalls { get; set; }
    public int WhereCalls { get; set; }
    public bool Capturing { get; set; }
    public long NextGraph { get; set; }
    public int GraphLaunches { get; set; }
    public List<string> OptimizerCalls { get; } = new();
    /// <summary>
    /// An object the proxy forwards to for every member of an interface it implements (a capability interface the
    /// proxied interface adds to IDirectGpuBackend, created with <see cref="MockDirectGpuBackend.CreateAs{TInterface}"/>).
    /// </summary>
    public object Extension { get; set; }
}

/// <summary>
/// DispatchProxy implementation that backs <see cref="MockDirectGpuBackend"/>.
/// Implements only the methods the chunker actually calls; everything else
/// throws <see cref="NotImplementedException"/>. The 470-method
/// IDirectGpuBackend surface is too large to stub by hand — this lets us
/// pretend to be a backend cheaply.
/// </summary>
public class MockDirectGpuBackend : DispatchProxy
{
    private MockBackendState _state;

    internal static IDirectGpuBackend Create(MockBackendState state)
    {
        var proxy = (MockDirectGpuBackend)Create<IDirectGpuBackend, MockDirectGpuBackend>();
        proxy._state = state;
        return (IDirectGpuBackend)(object)proxy;
    }

    /// <summary>A mock backend that also addresses sub-buffer views (as CUDA does), for ParameterBuffer view paths.</summary>
    internal static IDirectGpuBackend CreateWithBufferViews(MockBackendState state)
    {
        var proxy = (MockDirectGpuBackend)Create<IMockBufferViewsBackend, MockDirectGpuBackend>();
        proxy._state = state;
        return (IDirectGpuBackend)(object)proxy;
    }

    internal static IGpuGraphCapture CreateGraphCapture(MockBackendState state)
    {
        var proxy = (MockDirectGpuBackend)Create<IGpuGraphCapture, MockDirectGpuBackend>();
        proxy._state = state;
        return (IGpuGraphCapture)(object)proxy;
    }

    internal static IMultiTensorGpuOptimizerBackend CreateMultiTensor(MockBackendState state)
    {
        var proxy = (MockDirectGpuBackend)Create<IMultiTensorGpuOptimizerBackend, MockDirectGpuBackend>();
        proxy._state = state;
        return (IMultiTensorGpuOptimizerBackend)(object)proxy;
    }

    internal static IAdam8BitWeightDecayBackend CreateCompressedMoment(MockBackendState state)
    {
        var proxy = (MockDirectGpuBackend)Create<IAdam8BitWeightDecayBackend, MockDirectGpuBackend>();
        proxy._state = state;
        return (IAdam8BitWeightDecayBackend)(object)proxy;
    }

    internal static ICompressedMomentGpuOptimizerBackend CreateCompressedMomentWithoutDecay(MockBackendState state)
    {
        var proxy = (MockDirectGpuBackend)Create<ICompressedMomentGpuOptimizerBackend, MockDirectGpuBackend>();
        proxy._state = state;
        return (ICompressedMomentGpuOptimizerBackend)(object)proxy;
    }

    /// <summary>A mock backend proxying <typeparamref name="TInterface"/> (an IDirectGpuBackend that adds capability
    /// interfaces); members of the added interfaces go to <see cref="MockBackendState.Extension"/>.</summary>
    internal static IDirectGpuBackend CreateAs<TInterface>(MockBackendState state) where TInterface : class, IDirectGpuBackend
    {
        var proxy = (MockDirectGpuBackend)(object)Create<TInterface, MockDirectGpuBackend>();
        proxy._state = state;
        return (IDirectGpuBackend)(object)proxy;
    }

    protected override object Invoke(MethodInfo targetMethod, object[] args)
    {
        if (_state.ThrowOnCall.TryGetValue(targetMethod.Name, out var injected)) throw injected;
        if (_state.Extension is { } extension && targetMethod.DeclaringType is { } declaring
            && declaring != typeof(IDirectGpuBackend) && declaring.IsInstanceOfType(extension))
        {
            try { return targetMethod.Invoke(extension, args); }
            catch (TargetInvocationException ex) when (ex.InnerException is not null) { throw ex.InnerException; }
        }
        if (targetMethod.Name == "TryCreateView" && args.Length == 3 && args[2] is int viewCount)
            return new MockGpuBuffer(new float[viewCount]);   // a view: no allocation is recorded
        if (targetMethod.Name == "get_ViewsAreFreeAtAnyOffset") return true;
        if (targetMethod.Name == "AllocateIntBuffer" && ++_state.IntAllocationCalls == _state.FailIntAllocationAt)
            throw new InvalidOperationException("Injected integer allocation failure.");
        switch (targetMethod.Name)
        {
            // ── Identity / device info — implemented ──
            case "get_IsAvailable": return true;
            case "get_SupportsGraphCapture": return true;
            case "get_ContextIsLive": return true;
            case "IsStreamCapturing": return _state.Capturing;
            case "get_CaptureActiveOnThisThread": return _state.Capturing;
            case "StreamCaptureStatusRaw": return _state.Capturing ? 1 : 0;
            case "get_LastCaptureFailure":
            case "get_LastCaptureNodeCounts":
            case "CreateStepIo": return null;
            case "CaptureGraph":
                _state.Capturing = true;
                try
                {
                    ((Action)args[0])();
                    return new IntPtr(++_state.NextGraph);
                }
                finally { _state.Capturing = false; }
            case "LaunchCapturedGraph":
            case "EnqueueCapturedGraph": _state.GraphLaunches++; return null;
            case "DestroyCapturedGraph": return null;
            case "get_BackendName": return "Mock";
            case "get_DeviceType": return TensorDevice.OpenCL; // any value works
            case "get_DeviceName": return _state.DeviceName;
            case "get_DeviceVendor": return _state.DeviceVendor;
            case "get_ComputeUnits": return 1;
            case "get_GlobalMemoryBytes": return _state.GlobalMemoryBytes;
            case "get_LocalMemoryBytes": return 0L;
            case "get_MaxBufferAllocBytes": return _state.MaxBufferAllocBytes;
            case "get_TheoreticalGflops": return 0.0;
            case "Synchronize":
            {
                object synced = null;
                return synced;
            }
            case "Dispose": return null!;

            // ── Buffer allocation + download — what the chunker uses ──
            case "AllocateBuffer" when args.Length == 1 && args[0] is float[] arr:
            {
                long bytes = (long)arr.Length * sizeof(float);
                GpuBufferSizeGuard.EnsureFits("Mock", bytes, _state.MaxBufferAllocBytes, _state.DeviceName);
                _state.AllocationSizes.Add(arr.Length);
                // Copy so subsequent host writes don't affect the buffer.
                var copy = new float[arr.Length];
                Array.Copy(arr, copy, arr.Length);
                var buffer = new MockGpuBuffer(copy);
                _state.AllocatedBuffers.Add(buffer);
                return buffer;
            }
            case "SupportsElementType":
                return args[0] is GpuElementType.Float32;
            case "AllocateBuffer" when args.Length == 2 && args[0] is int typedSize && args[1] is GpuElementType.Float32:
            {
                _state.AllocationSizes.Add(typedSize);
                var buffer = new MockGpuBuffer(new float[typedSize]);
                _state.AllocatedBuffers.Add(buffer);
                return buffer;
            }
            case "AllocateBuffer" when args.Length == 1 && args[0] is int size:
            {
                long bytes = (long)size * sizeof(float);
                GpuBufferSizeGuard.EnsureFits("Mock", bytes, _state.MaxBufferAllocBytes, _state.DeviceName);
                _state.AllocationSizes.Add(size);
                var buffer = new MockGpuBuffer(new float[size]);
                _state.AllocatedBuffers.Add(buffer);
                return buffer;
            }
            case "DownloadBuffer" when args.Length == 1:
            {
                _state.DownloadBufferCalls++;
                var b = (MockGpuBuffer)args[0]!;
                var copy = new float[b.Size];
                Array.Copy(b.Data, copy, b.Size);
                return copy;
            }
            case "DownloadBuffer" when args.Length == 2:
            {
                _state.DownloadBufferCalls++;
                var b = (MockGpuBuffer)args[0];
                var dest = (float[])args[1];
                if (dest.Length < b.Size)
                    throw new ArgumentException("Destination array is too small.", nameof(args));
                Array.Copy(b.Data, dest, b.Size);
                object none = null;
                return none;
            }
            case "UploadBufferInPlace" when args.Length == 2 && args[0] is float[] uploadSrc && args[1] is MockGpuBuffer uploadDst:
            {
                _state.UploadInPlaceCalls++;
                if (uploadSrc.Length > uploadDst.Size)
                    throw new ArgumentException("Host data exceeds buffer capacity.", nameof(args));
                Array.Copy(uploadSrc, uploadDst.Data, uploadSrc.Length);
                object none = null;
                return none;
            }
            case "UploadIntBufferInPlace":
            {
                var ids = (int[])args[0];
                Buffer.BlockCopy(ids, 0, ((MockGpuBuffer)args[1]).Data, 0, ids.Length * sizeof(int));
                return null;
            }
            case "AllocateIntBuffer" when args.Length == 1 && args[0] is int intSize:
            {
                _state.AllocationSizes.Add(intSize);
                var intBuf = new MockGpuBuffer(new float[intSize]);
                _state.AllocatedBuffers.Add(intBuf);
                return intBuf;
            }
            case "AllocateIntBuffer" when args.Length == 1 && args[0] is int[] intArr:
            {
                _state.AllocationSizes.Add(intArr.Length);
                var encoded = new float[intArr.Length];
                for (int i = 0; i < intArr.Length; i++)
                {
#if NETCOREAPP
                    encoded[i] = BitConverter.Int32BitsToSingle(intArr[i]);
#else
                    unsafe
                    {
                        int bits = intArr[i];
                        encoded[i] = *(float*)&bits;
                    }
#endif
                }
                var intBuf = new MockGpuBuffer(encoded);
                _state.AllocatedBuffers.Add(intBuf);
                return intBuf;
            }
            case "AllocateByteBuffer" when args.Length == 1 && args[0] is int byteCount:
            {
                int floatSlots = Math.Max(1, (byteCount + sizeof(float) - 1) / sizeof(float));
                _state.AllocationSizes.Add(floatSlots);
                var byteBuf = new MockGpuBuffer(new float[floatSlots]);
                _state.AllocatedBuffers.Add(byteBuf);
                return byteBuf;
            }
            case "UploadByteBuffer":
            {
                object none = null;
                return none;
            }
            case "Copy" when args.Length == 5 && args[0] is MockGpuBuffer copySrc && args[2] is MockGpuBuffer copyDst:
            {
                int srcOff = (int)args[1];
                int dstOff = (int)args[3];
                int copyLen = (int)args[4];
                Array.Copy(copySrc.Data, srcOff, copyDst.Data, dstOff, copyLen);
                object none = null;
                return none;
            }
            case "Copy" when args.Length == 3 && args[0] is MockGpuBuffer copySrc3 && args[1] is MockGpuBuffer copyDst3:
            {
                int copyLen3 = (int)args[2];
                Array.Copy(copySrc3.Data, 0, copyDst3.Data, 0, copyLen3);
                object none = null;
                return none;
            }
            case "Add" when args.Length == 4 && args[0] is MockGpuBuffer addLeft && args[1] is MockGpuBuffer addRight && args[2] is MockGpuBuffer addOut:
            {
                int addLen = (int)args[3];
                for (int i = 0; i < addLen; i++)
                    addOut.Data[i] = addLeft.Data[i] + addRight.Data[i];
                object none = null;
                return none;
            }
            case "DotProduct" when args.Length == 4 && args[0] is MockGpuBuffer dotLeft && args[1] is MockGpuBuffer dotRight && args[2] is MockGpuBuffer dotOut:
            {
                int dotLen = (int)args[3];
                double sum = 0.0;
                for (int i = 0; i < dotLen; i++)
                    sum += (double)dotLeft.Data[i] * dotRight.Data[i];
                dotOut.Data[0] = (float)sum;
                object none = null;
                return none;
            }

            // Device-resident non-finite-gradient preflight used by compiled optimizers.
            case "Fill":
            {
                _state.FillCalls++;
                var output = (MockGpuBuffer)args[0]!;
                float value = (float)args[1]!;
                int size = (int)args[2]!;
                for (int i = 0; i < size; i++) output.Data[i] = value;
                return null!;
            }
            case "ClassifyFloat":
            {
                _state.ClassifyFloatCalls++;
                var input = (MockGpuBuffer)args[0]!;
                var output = (MockGpuBuffer)args[1]!;
                int mode = (int)args[2]!;
                int size = (int)args[3]!;
                if (mode != 2) throw new NotSupportedException("Mock ClassifyFloat supports isfinite mode only.");
                for (int i = 0; i < size; i++)
                    output.Data[i] = float.IsNaN(input.Data[i]) || float.IsInfinity(input.Data[i]) ? 0f : 1f;
                return null!;
            }
            case "Multiply":
            {
                _state.MultiplyCalls++;
                var left = (MockGpuBuffer)args[0]!;
                var right = (MockGpuBuffer)args[1]!;
                var output = (MockGpuBuffer)args[2]!;
                int size = (int)args[3]!;
                for (int i = 0; i < size; i++) output.Data[i] = left.Data[i] * right.Data[i];
                return null!;
            }
            case "Tanh":
            {
                _state.TanhCalls++;
                var input = (MockGpuBuffer)args[0]!;
                var output = (MockGpuBuffer)args[1]!;
                int size = (int)args[2]!;
                for (int i = 0; i < size; i++) output.Data[i] = MathF.Tanh(input.Data[i]);
                return null!;
            }
            case "EqualsKernel":
            {
                _state.EqualsCalls++;
                var left = (MockGpuBuffer)args[0]!;
                var right = (MockGpuBuffer)args[1]!;
                var output = (MockGpuBuffer)args[2]!;
                int size = (int)args[3]!;
                for (int i = 0; i < size; i++) output.Data[i] = left.Data[i] == right.Data[i] ? 1f : 0f;
                return null!;
            }
            case "NotEqualScalar":
            {
                _state.NotEqualsCalls++;
                var input = (MockGpuBuffer)args[0]!;
                var output = (MockGpuBuffer)args[1]!;
                float value = (float)args[2]!;
                int size = (int)args[3]!;
                for (int i = 0; i < size; i++) output.Data[i] = input.Data[i] != value ? 1f : 0f;
                return null!;
            }
            case "NotEqualsKernel":
            {
                _state.NotEqualsCalls++;
                var left = (MockGpuBuffer)args[0]!;
                var right = (MockGpuBuffer)args[1]!;
                var output = (MockGpuBuffer)args[2]!;
                int size = (int)args[3]!;
                for (int i = 0; i < size; i++) output.Data[i] = left.Data[i] != right.Data[i] ? 1f : 0f;
                return null!;
            }
            case "Where":
            {
                _state.WhereCalls++;
                var condition = (MockGpuBuffer)args[0]!;
                var whenTrue = (MockGpuBuffer)args[1]!;
                var whenFalse = (MockGpuBuffer)args[2]!;
                var output = (MockGpuBuffer)args[3]!;
                int size = (int)args[4]!;
                for (int i = 0; i < size; i++)
                    output.Data[i] = condition.Data[i] != 0f ? whenTrue.Data[i] : whenFalse.Data[i];
                return null!;
            }
            case "Min" when args.Length == 2:
            {
                _state.ScalarMinCalls++;
                var input = (MockGpuBuffer)args[0]!;
                int size = (int)args[1]!;
                float minimum = float.PositiveInfinity;
                for (int i = 0; i < size; i++) minimum = Math.Min(minimum, input.Data[i]);
                return minimum;
            }

            // Optimizer dispatch probes. These methods are void on IDirectGpuBackend; tests
            // verify the wrapper reached the backend and marked only the mutated tensors current.
            case "AdamUpdate":
            case "AdamWUpdate":
            case "SgdUpdate":
            case "SgdMomentumUpdate":
            case "RmspropUpdate":
            case "AdagradUpdate":
            case "NagUpdate":
            case "ProximalL1Update":
            case "LarsUpdate":
            case "LambUpdate":
            case "AdadeltaUpdate":
            case "AmsgradUpdate":
            case "AdamaxUpdate":
            case "LionUpdate":
            case "NadamUpdate":
            case "FtrlUpdate":
            case "AdamMultiTensorUpdate":
            case "AdamWMultiTensorUpdate":
            case "SgdMultiTensorUpdate":
            case "SparseAdamUpdate":
            case "SparseAdamWUpdate":
            case "SparseSgdUpdate":
            case "SparseSgdMomentumUpdate":
            case "SparseRmspropUpdate":
            case "SparseAdagradUpdate":
            case "SparseNagUpdate":
            case "SparseAdadeltaUpdate":
            case "SparseAmsgradUpdate":
            case "SparseAdamaxUpdate":
            case "SparseLionUpdate":
            case "SparseNadamUpdate":
            case "SparseFtrlUpdate":
            case "SparseProximalL1Update":
            case "AdamBf16Update":
            case "AdamUpdateBf16":
            case "AdamWUpdateBf16":
            case "Adam8BitUpdate":
                _state.OptimizerCalls.Add(targetMethod.Name);
                object noResult = null;
                return noResult;
        }
        throw new NotImplementedException(
            $"MockDirectGpuBackend does not implement {targetMethod.Name}. " +
            "Add a case in MockDirectGpuBackend.Invoke if your test exercises this op.");
    }
}
