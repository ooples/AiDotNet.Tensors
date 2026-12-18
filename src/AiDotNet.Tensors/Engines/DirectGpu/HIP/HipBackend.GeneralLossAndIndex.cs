// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

// Fused soft-target softmax cross-entropy (ISoftmaxCrossEntropyBackend) and fused MSE loss (IFusedMseLossBackend),
// plus the lazily compiled HIP module shared with IFusedIndexKernels (HipBackend.FusedIndexKernels.cs).
public sealed partial class HipBackend : ISoftmaxCrossEntropyBackend, IFusedMseLossBackend
{
    private const int GeneralOpsMaxGrid = 65535;
    private const int HipMseLossMaxLength = 1 << 22;

    private IntPtr _generalLossAndIndexModule;
    private bool? _generalLossAndIndexReady;

    private bool GeneralLossAndIndexReady
    {
        get
        {
            if (_generalLossAndIndexReady is { } ready) return ready;
            lock (_tunedSlotsLock)
            {
                if (_generalLossAndIndexReady is null)
                {
                    if (!IsAvailable)
                    {
                        _generalLossAndIndexReady = false;
                        return false;
                    }
                    // Bind this backend's device before the lazy load: a caller on a thread where another
                    // device's context is current would otherwise load the module into the wrong context.
                    ((IThreadContextBackend)this).EnsureContextCurrent();
                    var failure = CompileKernelModule(
                        HipGeneralLossAndIndexKernels.GetSource(), "general_loss_and_index",
                        ref _generalLossAndIndexModule, HipGeneralLossAndIndexKernels.GetKernelNames(), useFastMath: false);
                    if (failure is not null)
                        System.Diagnostics.Trace.TraceWarning($"HIP general loss/index kernels unavailable: {failure.Message}");
                    bool ok = failure is null;
                    foreach (var name in HipGeneralLossAndIndexKernels.GetKernelNames()) ok &= HasTunedKernel(name);
                    _generalLossAndIndexReady = ok;
                }
                return _generalLossAndIndexReady.Value;
            }
        }
    }

    private static uint GeneralOpsGrid1D(long totalElements)
        => (uint)Math.Min(GeneralOpsMaxGrid, Math.Max(1L, (totalElements + HipGeneralLossAndIndexKernels.GroupSize - 1) / HipGeneralLossAndIndexKernels.GroupSize));

    unsafe bool ISoftmaxCrossEntropyBackend.TrySoftmaxCrossEntropyForward(IGpuBuffer logits, IGpuBuffer target,
        IGpuBuffer rowStats, IGpuBuffer loss, IGpuBuffer count, int rows, int cols)
    {
        long n = (long)rows * cols;
        if (!IsAvailable || rows <= 0 || cols <= 0 || logits.Size < n || target.Size < n || rowStats.Size < 4L * rows
            || loss.Size < 1 || count.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr z = logits.Handle, t = target.Handle, stats = rowStats.Handle, l = loss.Handle, c = count.Handle;
        int r = rows, k = cols;
        uint rowGrid = (uint)Math.Min(GeneralOpsMaxGrid, Math.Max(1L, ((long)rows + 7) / 8));
        void** rargs = stackalloc void*[5];
        rargs[0] = &z; rargs[1] = &t; rargs[2] = &stats; rargs[3] = &r; rargs[4] = &k;
        LaunchKernel(TunedKernel("softmax_xent_rows"), rowGrid, HipGeneralLossAndIndexKernels.GroupSize, rargs);

        void** targs = stackalloc void*[4];
        targs[0] = &stats; targs[1] = &l; targs[2] = &c; targs[3] = &r;
        LaunchKernel(TunedKernel("softmax_xent_total"), 1, HipGeneralLossAndIndexKernels.GroupSize, targs);
        return true;
    }

    unsafe bool ISoftmaxCrossEntropyBackend.TrySoftmaxCrossEntropyBackward(IGpuBuffer logits, IGpuBuffer target,
        IGpuBuffer rowStats, IGpuBuffer count, IGpuBuffer gradOutput, IGpuBuffer gradLogits, int rows, int cols, bool add)
    {
        long n = (long)rows * cols;
        if (!IsAvailable || rows <= 0 || cols <= 0 || logits.Size < n || target.Size < n || gradLogits.Size < n
            || rowStats.Size < 4L * rows || count.Size < 1 || gradOutput.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr z = logits.Handle, t = target.Handle, stats = rowStats.Handle, c = count.Handle, g = gradOutput.Handle, d = gradLogits.Handle;
        int r = rows, k = cols, a = add ? 1 : 0;
        void** args = stackalloc void*[9];
        args[0] = &z; args[1] = &t; args[2] = &stats; args[3] = &c; args[4] = &g; args[5] = &d;
        args[6] = &r; args[7] = &k; args[8] = &a;
        LaunchKernel(TunedKernel("softmax_xent_backward"), GeneralOpsGrid1D(n), HipGeneralLossAndIndexKernels.GroupSize, args);
        return true;
    }

    unsafe bool IFusedMseLossBackend.TryMseLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int length)
    {
        if (!IsAvailable || length <= 0 || length > HipMseLossMaxLength || predictions.Size < length
            || targets.Size < length || loss.Size < 1 || !GeneralLossAndIndexReady)
            return false;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr p = predictions.Handle, y = targets.Handle, l = loss.Handle;
        int n = length;
        void** args = stackalloc void*[4];
        args[0] = &p; args[1] = &y; args[2] = &l; args[3] = &n;
        LaunchKernel(TunedKernel("mse_loss_mean"), 1, HipGeneralLossAndIndexKernels.GroupSize, args);
        return true;
    }

    unsafe bool IFusedMseLossBackend.TryMseLossBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradLoss,
        IGpuBuffer gradPredictions, IGpuBuffer? gradTargets, int length)
    {
        if (!IsAvailable || length <= 0 || predictions.Size < length || targets.Size < length || gradLoss.Size < 1
            || gradPredictions.Size < length || (gradTargets is not null && gradTargets.Size < length)
            || !GeneralLossAndIndexReady)
            return false;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr p = predictions.Handle, y = targets.Handle, g = gradLoss.Handle, dp = gradPredictions.Handle;
        IntPtr dy = gradTargets is not null ? gradTargets.Handle : dp;
        int n = length, hasDy = gradTargets is not null ? 1 : 0;
        void** args = stackalloc void*[7];
        args[0] = &p; args[1] = &y; args[2] = &g; args[3] = &dp; args[4] = &dy; args[5] = &n; args[6] = &hasDy;
        LaunchKernel(TunedKernel("mse_loss_backward_fused"), GeneralOpsGrid1D(n), HipGeneralLossAndIndexKernels.GroupSize, args);
        return true;
    }
}
