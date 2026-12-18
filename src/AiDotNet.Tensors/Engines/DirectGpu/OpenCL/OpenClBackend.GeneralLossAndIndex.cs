// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL
{
    // Fused soft-target softmax cross-entropy (ISoftmaxCrossEntropyBackend) and fused MSE loss (IFusedMseLossBackend),
    // plus the lazily compiled OpenCL program shared with IFusedIndexKernels (OpenClBackend.FusedIndexKernels.cs).
    public sealed partial class OpenClBackend : ISoftmaxCrossEntropyBackend, IFusedMseLossBackend
    {
        private const int GeneralOpsMaxGroups = 65535;
        private const int OpenClMseLossMaxLength = 1 << 22;

        // 0 not yet asked, 1 ready, 2 declined.
        private int _generalLossAndIndexReady;

        internal bool GeneralLossAndIndexReady
        {
            get
            {
                int cached = System.Threading.Volatile.Read(ref _generalLossAndIndexReady);
                if (cached != 0) return cached == 1;
                lock (_tunedSlotsLock)
                {
                    if (_generalLossAndIndexReady == 0)
                        System.Threading.Volatile.Write(ref _generalLossAndIndexReady, CompileGeneralLossAndIndexModule() ? 1 : 2);
                    return _generalLossAndIndexReady == 1;
                }
            }
        }

        private bool CompileGeneralLossAndIndexModule()
        {
            var context = _context;
            if (context is null || !IsAvailable) return false;
            try
            {
                var program = CompileOrLoadCached(OpenClGeneralLossAndIndexKernels.GetSource(),
                    OpenClBuildOptions.SafeMathFlags, "general loss/index kernels");
                var built = new List<(string, DirectOpenClKernel)>();
                try
                {
                    foreach (var name in OpenClGeneralLossAndIndexKernels.GetKernelNames())
                        built.Add((name, new DirectOpenClKernel(context, program, name)));
                }
                catch
                {
                    foreach (var (_, kernel) in built) kernel.Dispose();
                    program.Dispose();
                    throw;
                }
                _programs.Add(program);
                foreach (var (name, kernel) in built) _kernelCache[name] = kernel;
                foreach (var name in OpenClGeneralLossAndIndexKernels.GetKernelNames())
                {
                    int size = KernelWorkGroupSize(name);
                    if (size == 0) size = (int)Math.Min(_maxWorkGroupSize, (ulong)int.MaxValue);
                    if (size < OpenClGeneralLossAndIndexKernels.GroupSize)
                    {
                        System.Diagnostics.Trace.TraceWarning(
                            $"OpenCL general loss/index kernels unavailable: '{name}' runs at most {size} work-items.");
                        return false;
                    }
                }
                return true;
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"OpenCL general loss/index kernels unavailable: {ex.Message}");
                return false;
            }
        }

        private static int GeneralOpsGlobalSize1D(long totalElements)
        {
            long groups = Math.Min(GeneralOpsMaxGroups, Math.Max(1L,
                (totalElements + OpenClGeneralLossAndIndexKernels.GroupSize - 1) / OpenClGeneralLossAndIndexKernels.GroupSize));
            return (int)(groups * OpenClGeneralLossAndIndexKernels.GroupSize);
        }

        bool ISoftmaxCrossEntropyBackend.TrySoftmaxCrossEntropyForward(IGpuBuffer logits, IGpuBuffer target,
            IGpuBuffer rowStats, IGpuBuffer loss, IGpuBuffer count, int rows, int cols)
        {
            long n = (long)rows * cols;
            if (!IsAvailable || rows <= 0 || cols <= 0 || logits.Size < n || target.Size < n || rowStats.Size < 4L * rows
                || loss.Size < 1 || count.Size < 1 || !GeneralLossAndIndexReady)
                return false;

            int rowGroups = (int)Math.Min(GeneralOpsMaxGroups, Math.Max(1L, ((long)rows + 7) / 8));
            var rowsKernel = _kernelCache["softmax_xent_rows"];
            rowsKernel.SetArg(0, BufferHandle(logits));
            rowsKernel.SetArg(1, BufferHandle(target));
            rowsKernel.SetArg(2, BufferHandle(rowStats));
            rowsKernel.SetArg(3, rows);
            rowsKernel.SetArg(4, cols);
            rowsKernel.Execute1D(rowGroups * OpenClGeneralLossAndIndexKernels.GroupSize, OpenClGeneralLossAndIndexKernels.GroupSize);

            var totalKernel = _kernelCache["softmax_xent_total"];
            totalKernel.SetArg(0, BufferHandle(rowStats));
            totalKernel.SetArg(1, BufferHandle(loss));
            totalKernel.SetArg(2, BufferHandle(count));
            totalKernel.SetArg(3, rows);
            totalKernel.Execute1D(OpenClGeneralLossAndIndexKernels.GroupSize, OpenClGeneralLossAndIndexKernels.GroupSize);
            return true;
        }

        bool ISoftmaxCrossEntropyBackend.TrySoftmaxCrossEntropyBackward(IGpuBuffer logits, IGpuBuffer target,
            IGpuBuffer rowStats, IGpuBuffer count, IGpuBuffer gradOutput, IGpuBuffer gradLogits, int rows, int cols, bool add)
        {
            long n = (long)rows * cols;
            if (!IsAvailable || rows <= 0 || cols <= 0 || logits.Size < n || target.Size < n || gradLogits.Size < n
                || rowStats.Size < 4L * rows || count.Size < 1 || gradOutput.Size < 1 || !GeneralLossAndIndexReady)
                return false;

            var kernel = _kernelCache["softmax_xent_backward"];
            kernel.SetArg(0, BufferHandle(logits));
            kernel.SetArg(1, BufferHandle(target));
            kernel.SetArg(2, BufferHandle(rowStats));
            kernel.SetArg(3, BufferHandle(count));
            kernel.SetArg(4, BufferHandle(gradOutput));
            kernel.SetArg(5, BufferHandle(gradLogits));
            kernel.SetArg(6, rows);
            kernel.SetArg(7, cols);
            kernel.SetArg(8, add ? 1 : 0);
            kernel.Execute1D(GeneralOpsGlobalSize1D(n), OpenClGeneralLossAndIndexKernels.GroupSize);
            return true;
        }

        bool IFusedMseLossBackend.TryMseLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int length)
        {
            if (!IsAvailable || length <= 0 || length > OpenClMseLossMaxLength || predictions.Size < length
                || targets.Size < length || loss.Size < 1 || !GeneralLossAndIndexReady)
                return false;

            var kernel = _kernelCache["mse_loss_mean"];
            kernel.SetArg(0, BufferHandle(predictions));
            kernel.SetArg(1, BufferHandle(targets));
            kernel.SetArg(2, BufferHandle(loss));
            kernel.SetArg(3, length);
            kernel.Execute1D(OpenClGeneralLossAndIndexKernels.GroupSize, OpenClGeneralLossAndIndexKernels.GroupSize);
            return true;
        }

        bool IFusedMseLossBackend.TryMseLossBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradLoss,
            IGpuBuffer gradPredictions, IGpuBuffer? gradTargets, int length)
        {
            if (!IsAvailable || length <= 0 || predictions.Size < length || targets.Size < length || gradLoss.Size < 1
                || gradPredictions.Size < length || (gradTargets is not null && gradTargets.Size < length)
                || !GeneralLossAndIndexReady)
                return false;

            var kernel = _kernelCache["mse_loss_backward_fused"];
            kernel.SetArg(0, BufferHandle(predictions));
            kernel.SetArg(1, BufferHandle(targets));
            kernel.SetArg(2, BufferHandle(gradLoss));
            kernel.SetArg(3, BufferHandle(gradPredictions));
            kernel.SetArg(4, BufferHandle(gradTargets ?? gradPredictions));
            kernel.SetArg(5, length);
            kernel.SetArg(6, gradTargets is not null ? 1 : 0);
            kernel.Execute1D(GeneralOpsGlobalSize1D(length), OpenClGeneralLossAndIndexKernels.GroupSize);
            return true;
        }
    }
}
