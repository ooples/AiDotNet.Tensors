// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

// The jagged-rows grouped GEMM (IGroupedGemmBackend): one vendor-BLAS GEMM per non-empty group on buffer views, which
// this backend creates at any offset (ViewGroupedGemm). Offsets already on the device (IDeviceOffsetsGroupedGemmBackend)
// run GroupedGemmKernelTemplate's HIP dialect, compiled on first need, so they are never read back.
public sealed partial class HipBackend : IGroupedGemmBackend, IDeviceOffsetsGroupedGemmBackend
{
    private System.IntPtr _groupedGemmModule;
    // 0 not yet asked, 1 ready, 2 declined.
    private int _groupedGemmReady;

    private bool GroupedGemmReady
    {
        get
        {
            int cached = System.Threading.Volatile.Read(ref _groupedGemmReady);
            if (cached != 0) return cached == 1;
            lock (_tunedSlotsLock)
            {
                if (_groupedGemmReady == 0)
                {
                    var failure = CompileKernelModule(GroupedGemmKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip),
                        "grouped_gemm_kernels", ref _groupedGemmModule, GroupedGemmKernelTemplate.GetKernelNames(), useFastMath: false);
                    if (failure is not null)
                        System.Diagnostics.Trace.TraceWarning($"HIP grouped GEMM kernels unavailable: {failure.Message}");
                    bool ok = failure is null;
                    foreach (var name in GroupedGemmKernelTemplate.GetKernelNames()) ok &= HasTunedKernel(name);
                    System.Threading.Volatile.Write(ref _groupedGemmReady, ok ? 1 : 2);
                }
                return _groupedGemmReady == 1;
            }
        }
    }

    private unsafe void LaunchGroupedGemm(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
    {
        System.IntPtr* handles = stackalloc System.IntPtr[buffers.Length];
        int* values = stackalloc int[ints.Length];
        void** args = stackalloc void*[buffers.Length + ints.Length];
        for (int i = 0; i < buffers.Length; i++) { handles[i] = buffers[i].Handle; args[i] = &handles[i]; }
        for (int i = 0; i < ints.Length; i++) { values[i] = ints[i]; args[buffers.Length + i] = &values[i]; }
        LaunchKernel(TunedKernel(kernelName), (uint)groups, (uint)GroupedGemmKernelTemplate.GroupSize, args);
    }

    bool IGroupedGemmBackend.TryGroupedRowsGemm(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, int[] ends, int m, int n, int k,
        bool transposeB, IGpuBuffer? bias, bool biasPerGroup)
        => ViewGroupedGemm.TryForward(this, a, b, y, ends, m, n, k, transposeB, bias, biasPerGroup);

    bool IGroupedGemmBackend.TryGroupedRowsWeightGrad(IGpuBuffer a, IGpuBuffer c, IGpuBuffer w, int[] ends, int m, int k, int n)
        => ViewGroupedGemm.TryWeightGrad(this, a, c, w, ends, m, k, n);

    bool IDeviceOffsetsGroupedGemmBackend.TryGroupedRowsGemmFloatEnds(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, IGpuBuffer floatEnds,
        int groups, int m, int n, int k, bool transposeB, IGpuBuffer? gatherIndices, int aRows, bool relu)
        => GroupedGemmReady && PortableGroupedGemm.TryForwardFloatEnds(LaunchGroupedGemm, a, b, y, floatEnds, groups, m, n, k, transposeB,
            gatherIndices, aRows, relu);

    bool IDeviceOffsetsGroupedGemmBackend.TryGroupedRowsWeightGradFloatEnds(IGpuBuffer a, IGpuBuffer c, IGpuBuffer w, IGpuBuffer floatEnds,
        int groups, int m, int k, int n, IGpuBuffer? gatherIndices, int aRows)
        => GroupedGemmReady && PortableGroupedGemm.TryWeightGradFloatEnds(LaunchGroupedGemm, a, c, w, floatEnds, groups, m, k, n,
            gatherIndices, aRows);
}
