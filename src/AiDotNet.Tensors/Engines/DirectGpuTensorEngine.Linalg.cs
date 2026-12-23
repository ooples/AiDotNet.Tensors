// Copyright (c) CrowdTrainer LLC. All rights reserved.
// DirectGpuTensorEngine GPU routing for torch.linalg decompositions (#211).
// Each method tries the GPU path (via ILinalgBackend on the active backend)
// and falls back to the managed CPU implementation when:
//   - the active backend doesn't advertise ILinalgBackend, or
//   - the problem size exceeds the per-backend kernel limit, or
//   - the kernel launch throws (e.g. driver rejected the shader).
//
// The GPU kernels we ship today are self-contained: one workgroup per batch
// slice, with the matrix dimension bounded by the workgroup-size limit
// (typically n ≤ 256 on Vulkan/WebGPU/OpenCL, ≤ 1024 on CUDA/HIP/Metal).
// Beyond that we transparently route through the managed tier.

using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    // Chosen conservatively to cover every backend's workgroup-size cap.
    // Matrices larger than this route to CPU. Individual backends support more
    // (CUDA/HIP up to 1024); this cap is the common-denominator safety net.
    private const int GpuLinalgMaxN = 256;

    // Every backend's Cholesky kernel strides its loops over the workgroup and keeps the matrix in device memory (no
    // per-n workgroup arrays), so it takes larger matrices than the common cap; past this one block per matrix gets slow.
    private const int GpuCholeskyMaxN = 1024;

    /// <summary>
    /// True when the backend's linalg kernels built; false sends the caller to
    /// the CPU fallback (every <see cref="ILinalgBackend"/> reports it).
    /// </summary>
    private static bool BackendLinalgReady(IDirectGpuBackend backend)
        => backend is ILinalgBackend linalg && linalg.LinalgKernelsReady;

    /// <summary>
    /// Per-backend hard cap on Eigh's matrix dimension. Each backend's
    /// shader statically provisions its Ash/Vsh workgroup arrays, and
    /// exceeding those bounds silently reads/writes past the workgroup
    /// memory region. Each backend reports its own bound next to its kernels.
    /// </summary>
    private static int BackendEighMaxN(IDirectGpuBackend backend)
        => backend is ILinalgBackend linalg ? linalg.LinalgEighMaxN : 0;

    /// <summary>
    /// GPU-accelerated Cholesky. Returns null on unsupported backends or
    /// oversized matrices so callers fall back to the CPU path.
    /// </summary>
    internal (Tensor<float>? Factor, Tensor<int>? Info) TryGpuCholesky(
        Tensor<float> input, bool upper, bool readInfo = true)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend)) return (null, null);
        if (backend is not ILinalgBackend lin) return (null, null);
        if (!BackendLinalgReady(backend)) return (null, null);

        int rank = input.Rank;
        if (rank < 2) return (null, null);
        int n = input.Shape[rank - 1];
        if (input.Shape[rank - 2] != n) return (null, null);
        if (n == 0) return (null, null); // Empty matrix — fall back to CPU.
        // Without an info read a 2-D matrix past one leaf factors blockwise (GEMM-dominated, any size); the one-block
        // kernel reports the failing minor, so a caller that reads info keeps it.
        if (!readInfo && rank == 2 && n > GpuBlockedLinalgLeaf)
        {
            // True-fp32 Schur-complement GEMMs, as in CholeskyInverse.
            var previous = Helpers.BlasProvider.GetThreadLocalDeterministicMode();
            Helpers.BlasProvider.SetThreadLocalDeterministicMode(true);
            try
            {
                // The caller records the whole factorization as one Linalg.Cholesky entry: the blocked GEMMs, slices and
                // concatenations must not record their own, or a tape walking its entries sends a second gradient.
                using (new Autodiff.NoGradScope<float>())
                {
                    // An upper factor reads A's upper triangle: factor Aᵀ (whose lower triangle it is) and transpose back.
                    var lowerSource = upper ? TensorTranspose(input).Contiguous() : input;
                    if (BlockedCholeskyAndInverse(lowerSource, n, needInverse: false) is { } blocked)
                        return (upper ? TensorTranspose(blocked.L).Contiguous() : blocked.L, new Tensor<int>(new[] { 0 }));
                }
            }
            finally { Helpers.BlasProvider.SetThreadLocalDeterministicMode(previous); }
        }
        if (n > GpuCholeskyMaxN) return (null, null);

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];
        if (batch == 0) return (null, null);

        // An info that is never read needs no zero-fill: a transient device scratch buffer is enough and keeps the
        // factorization free of host transfers (so it records into a graph).
        OwnedBuffer inBuf = default, infoBuf = default, outBuf = default;
        try
        {
            inBuf = GetOrAllocateBuffer(backend, input);
            infoBuf = readInfo
                ? AllocateInt32Buffer(backend, batch)
                : AllocateTransientScratch(backend, Math.Max(1, batch), fullyWritten: true);
            outBuf = AllocateFullyWrittenOutputBuffer(backend, batch * n * n);
            lin.LinalgCholesky(inBuf.Buffer, outBuf.Buffer, infoBuf.Buffer, batch, n, upper);
            var factor = DeferTensorResult<float>(backend, outBuf.Buffer, batch * n * n, (int[])input._shape.Clone());
            outBuf.RelinquishOwnership();
            if (!readInfo) return (factor, new Tensor<int>(new[] { 0 }));
            var infoArr = DownloadInt32(backend, infoBuf.Buffer, batch);
            var infoTensor = BuildInfoTensor(input._shape, infoArr);
            return (factor, infoTensor);
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuCholesky", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return (null, null);
        }
        finally
        {
            // Without the info read nothing waits for the kernel: release owned buffers only after queued work
            // (CUDA's legacy allocator can free a buffer the queued kernel still reads). After the info read
            // the kernel is done and this is a plain release.
            outBuf.DisposeAfterQueuedUse(backend);
            infoBuf.DisposeAfterQueuedUse(backend);
            inBuf.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// A⁻¹ from A's Cholesky factor on the device: M = L⁻¹ by a column-parallel triangular inverse, then A⁻¹ = Mᵀ·M by
    /// the engine's GEMM (an upper factor U is transposed to L = Uᵀ first). The factor stays resident, so there is no
    /// host round trip. Null when the backend has no such kernel.
    /// </summary>
    internal Tensor<float>? TryGpuCholeskyInverse(Tensor<float> factor, bool upper)
    {
        // The GEMMs run in true fp32 (as torch's cuSOLVER path does): TF32's 10-bit mantissa would cost an inverse
        // of a badly conditioned matrix most of its accuracy.
        var previous = Helpers.BlasProvider.GetThreadLocalDeterministicMode();
        Helpers.BlasProvider.SetThreadLocalDeterministicMode(true);
        try { return CholeskyInverseCore(factor, upper); }
        finally { Helpers.BlasProvider.SetThreadLocalDeterministicMode(previous); }
    }

    private Tensor<float>? CholeskyInverseCore(Tensor<float> factor, bool upper)
    {
        int rank = factor.Rank;
        if (rank < 2) return null;
        int n = factor.Shape[rank - 1];
        if (factor.Shape[rank - 2] != n || n == 0) return null;
        if (rank == 2 && n > GpuBlockedLinalgLeaf)
        {
            var lowerFactor = upper ? TensorTranspose(factor).Contiguous() : factor;
            if (BlockedLowerInverse(lowerFactor, n) is not { } m) return null;
            return TensorMatMul(TensorTranspose(m).Contiguous(), m);
        }
        if (n > GpuCholeskyMaxN) return null;
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= factor._shape[i];
        if (batch == 0) return null;
        var swap = new int[rank];
        for (int i = 0; i < rank; i++) swap[i] = i;
        swap[rank - 2] = rank - 1;
        swap[rank - 1] = rank - 2;
        var lower = upper ? TensorPermute(factor, swap) : factor;
        if (LowerInverseLeaf(lower, batch, n, factor._shape) is not { } inverse) return null;
        // A⁻¹ = Mᵀ·M.
        return TensorMatMul(TensorPermute(inverse, swap).Contiguous(), inverse);
    }

    // Leaf size of the blocked device factorization and triangular inverse: leaves run the one-block kernels, everything
    // above them is GEMMs.
    private const int GpuBlockedLinalgLeaf = 128;

    private static int BlockedSplit(int n)
        => (n / 2 + GpuBlockedLinalgLeaf - 1) / GpuBlockedLinalgLeaf * GpuBlockedLinalgLeaf;

    /// <summary>
    /// The lower Cholesky factor L of an n×n SPD matrix and M = L⁻¹, recursively and GEMM-dominated:
    /// (L11, M11) of A11; L21 = A21·M11ᵀ; (L22, M22) of A22 − L21·L21ᵀ; M21 = −M22·L21·M11. Carrying M up the recursion
    /// gives each level the inverse of its leading block for one GEMM pair instead of a fresh inverse per level. A failed
    /// leaf leaves a zero pivot, so the factor and anything derived from it turn non-finite. Null when a leaf cannot run
    /// on the device. With <paramref name="needInverse"/> false (a caller that wants only the factor) M is null, and
    /// only the leading blocks the panel solves read are inverted.
    /// </summary>
    private (Tensor<float> L, Tensor<float>? M)? BlockedCholeskyAndInverse(Tensor<float> a, int n, bool needInverse = true)
    {
        if (n <= GpuBlockedLinalgLeaf)
        {
            if (TryGpuCholesky(a, upper: false, readInfo: false).Factor is not { } leaf) return null;
            if (!needInverse) return (leaf, null);
            if (LowerInverseLeaf(leaf, 1, n, leaf._shape) is not { } leafInverse) return null;
            return (leaf, leafInverse);
        }
        int n1 = BlockedSplit(n), n2 = n - n1;
        if (BlockedCholeskyAndInverse(TensorSlice(a, new[] { 0, 0 }, new[] { n1, n1 }), n1) is not { M: { } m11 } top) return null;
        var l21 = TensorMatMul(TensorSlice(a, new[] { n1, 0 }, new[] { n2, n1 }), TensorTranspose(m11).Contiguous());
        var schur = TensorSubtract(TensorSlice(a, new[] { n1, n1 }, new[] { n2, n2 }),
            TensorMatMul(l21, TensorTranspose(l21).Contiguous()));
        if (BlockedCholeskyAndInverse(schur, n2, needInverse) is not { } bottom) return null;
        var factor = AssembleLower(top.L, l21, bottom.L, n1, n2);
        if (!needInverse || bottom.M is not { } m22) return (factor, null);
        var m21 = TensorMultiplyScalar(TensorMatMul(m22, TensorMatMul(l21, m11)), -1f);
        return (factor, AssembleLower(m11, m21, m22, n1, n2));
    }

    /// <summary>
    /// M = L⁻¹ for an n×n lower-triangular L on the device: [L11 0; L21 L22]⁻¹ = [M11 0; −M22·L21·M11 M22], leaves by
    /// the column-parallel kernel. Null when a leaf cannot run on the device.
    /// </summary>
    private Tensor<float>? BlockedLowerInverse(Tensor<float> l, int n)
    {
        if (n <= GpuBlockedLinalgLeaf) return LowerInverseLeaf(l, 1, n, l._shape);
        int n1 = BlockedSplit(n), n2 = n - n1;
        var m11 = BlockedLowerInverse(TensorSlice(l, new[] { 0, 0 }, new[] { n1, n1 }), n1);
        var m22 = BlockedLowerInverse(TensorSlice(l, new[] { n1, n1 }, new[] { n2, n2 }), n2);
        if (m11 is null || m22 is null) return null;
        var m21 = TensorMultiplyScalar(TensorMatMul(m22, TensorMatMul(TensorSlice(l, new[] { n1, 0 }, new[] { n2, n1 }), m11)), -1f);
        return AssembleLower(m11, m21, m22, n1, n2);
    }

    // [x11 0; x21 x22] from its blocks; the zero block is filled on the device.
    private Tensor<float> AssembleLower(Tensor<float> x11, Tensor<float> x21, Tensor<float> x22, int n1, int n2)
        => TensorConcatenate(new[]
        {
            TensorConcatenate(new[] { x11.Contiguous(), TensorZerosLike(TensorTranspose(x21)) }, 1),
            TensorConcatenate(new[] { x21.Contiguous(), x22.Contiguous() }, 1),
        }, 0);

    // The column-parallel triangular-inverse kernel over batch slices of size n×n; null when the backend has no kernel.
    private Tensor<float>? LowerInverseLeaf(Tensor<float> lower, int batch, int n, int[] shape)
    {
        if (!lower.IsContiguous) lower = lower.Contiguous();
        // The lease first: the backend lookup needs it (strict leases), and it keeps the engine open through the launch.
        using var lease = EnterGpuOp();
        if (!lease.Held) return null;
        if (!TryGetBackend(out var backend) || backend is not DirectGpu.ITriangularInverseBackend triangular) return null;
        OwnedBuffer inBuf = default, outBuf = default;
        try
        {
            inBuf = GetOrAllocateBuffer(backend, lower);
            outBuf = AllocateFullyWrittenOutputBuffer(backend, batch * n * n);
            if (!triangular.TryLinalgLowerTriangularInverse(inBuf.Buffer, outBuf.Buffer, batch, n)) return null;
            var result = DeferTensorResult<float>(backend, outBuf.Buffer, batch * n * n, (int[])shape.Clone());
            outBuf.RelinquishOwnership();
            return result;
        }
        catch (NotSupportedException capabilityGap)
        {
            // A kernel the device cannot build or bind: the caller takes its CPU path.
            GpuLaunchProbe.OnFallback("LinalgLowerTriangularInverse", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
        finally
        {
            // The result's readback is deferred, so nothing has waited for the kernel: owned buffers are released
            // only after queued work completes.
            outBuf.DisposeAfterQueuedUse(backend);
            inBuf.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>GPU-accelerated LU factor. See <see cref="TryGpuCholesky"/> for semantics.</summary>
    internal (Tensor<float>? LU, Tensor<int>? Pivots) TryGpuLuFactor(Tensor<float> input)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend)) return (null, null);
        if (backend is not ILinalgBackend lin) return (null, null);
        if (!BackendLinalgReady(backend)) return (null, null);

        int rank = input.Rank;
        if (rank < 2) return (null, null);
        int m = input.Shape[rank - 2];
        int n = input.Shape[rank - 1];
        if (m == 0 || n == 0) return (null, null); // Empty matrix — fall back to CPU.
        if (Math.Max(m, n) > GpuLinalgMaxN) return (null, null);
        int k = Math.Min(m, n);

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];
        if (batch == 0) return (null, null);

        OwnedBuffer inBuf = default, pivBuf = default, outBuf = default;
        try
        {
            inBuf = GetOrAllocateBuffer(backend, input);
            pivBuf = AllocateInt32Buffer(backend, batch * k);
            outBuf = AllocateFullyWrittenOutputBuffer(backend, batch * m * n);
            lin.LinalgLuFactor(inBuf.Buffer, outBuf.Buffer, pivBuf.Buffer, batch, m, n);
            var lu = DeferTensorResult<float>(backend, outBuf.Buffer, batch * m * n, (int[])input._shape.Clone());
            outBuf.RelinquishOwnership();
            var pivArr = DownloadInt32(backend, pivBuf.Buffer, batch * k);
            var pivShape = new int[rank - 1];
            for (int i = 0; i < rank - 2; i++) pivShape[i] = input._shape[i];
            pivShape[rank - 2] = k;
            var pivots = new Tensor<int>(pivArr, pivShape);
            return (lu, pivots);
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuLuFactor", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return (null, null);
        }
        finally
        {
            outBuf.DisposeAfterQueuedUse(backend);
            pivBuf.DisposeAfterQueuedUse(backend);
            inBuf.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>GPU-accelerated reduced QR via Modified Gram–Schmidt.</summary>
    internal (Tensor<float>? Q, Tensor<float>? R) TryGpuQrReduced(
        Tensor<float> input, bool directOnly = false)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend)) return (null, null);
        if (backend is not ILinalgBackend lin) return (null, null);
        if (!BackendLinalgReady(backend)) return (null, null);

        int rank = input.Rank;
        if (rank < 2) return (null, null);
        int m = input.Shape[rank - 2];
        int n = input.Shape[rank - 1];
        if (m == 0 || n == 0) return (null, null); // Empty matrix — fall back to CPU.
        if (Math.Max(m, n) > GpuLinalgMaxN) return (null, null);
        int k = Math.Min(m, n);

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];
        if (batch == 0) return (null, null);

        if (directOnly && backend is not IExtendedLinalgBackend)
            return (null, null);

        OwnedBuffer inBuf = default, qBuf = default, rBuf = default;
        try
        {
            inBuf = GetOrAllocateBuffer(backend, input);
            qBuf = AllocateFullyWrittenOutputBuffer(backend, batch * m * k);
            // Keep rBuf zero-initialized in case a backend kernel writes only the upper triangle of R.
            rBuf = AllocateOutputBuffer(backend, batch * k * n);
            if (directOnly && backend is IExtendedLinalgBackend extended)
                extended.LinalgQrReducedDirect(inBuf.Buffer, qBuf.Buffer, rBuf.Buffer, batch, m, n);
            else
                lin.LinalgQrReduced(inBuf.Buffer, qBuf.Buffer, rBuf.Buffer, batch, m, n);
            var qShape = (int[])input._shape.Clone();
            qShape[rank - 1] = k;
            var rShape = (int[])input._shape.Clone();
            rShape[rank - 2] = k;
            var q = DeferTensorResult<float>(backend, qBuf.Buffer, batch * m * k, qShape);
            qBuf.RelinquishOwnership();
            var r = DeferTensorResult<float>(backend, rBuf.Buffer, batch * k * n, rShape);
            rBuf.RelinquishOwnership();
            return (q, r);
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuQrReduced", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return (null, null);
        }
        finally
        {
            rBuf.DisposeAfterQueuedUse(backend);
            qBuf.DisposeAfterQueuedUse(backend);
            inBuf.DisposeAfterQueuedUse(backend);
        }
    }

    // NOTE on buffer lifetimes in this file: each output buffer is handed to
    // DeferTensorResult<float> (zero eager host-array allocation) followed by
    // RelinquishOwnership(). Remaining owned input/scratch/unhanded-off buffers
    // are released via DisposeAfterQueuedUse(backend) in finally so queued
    // kernels never race with immediate device-memory frees.

    /// <summary>
    /// GPU-accelerated symmetric eigendecomposition. Linalg.Eigh does not use it: the kernels stop when the entries off the
    /// diagonal are below a fixed 1e-7, so a matrix of entries near 1e-5 or smaller gets wrong eigenvalues.
    /// </summary>
    internal (Tensor<float>? Eigenvalues, Tensor<float>? Eigenvectors) TryGpuEigh(
        Tensor<float> input, bool upper)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend)) return (null, null);
        if (backend is not ILinalgBackend lin) return (null, null);
        if (!BackendLinalgReady(backend)) return (null, null);

        int rank = input.Rank;
        if (rank < 2) return (null, null);
        int n = input.Shape[rank - 1];
        if (input.Shape[rank - 2] != n) return (null, null);
        if (n == 0) return (null, null); // Empty matrix — fall back to CPU.
        // Per-backend cap: WebGPU's shader ships with 32×32 workgroup arrays,
        // everyone else provisions 64×64. Above the backend's cap we fall
        // back to the CPU Jacobi path instead of overrunning workgroup memory.
        if (n > BackendEighMaxN(backend)) return (null, null);

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];
        if (batch == 0) return (null, null);

        if (!upper && backend is not IExtendedLinalgBackend)
            return (null, null);

        OwnedBuffer inBuf = default, wBuf = default, vBuf = default;
        try
        {
            inBuf = GetOrAllocateBuffer(backend, input);
            wBuf = AllocateFullyWrittenOutputBuffer(backend, batch * n);
            vBuf = AllocateFullyWrittenOutputBuffer(backend, batch * n * n);
            if (backend is IExtendedLinalgBackend extended)
                extended.LinalgEighSymmetric(inBuf.Buffer, wBuf.Buffer, vBuf.Buffer, batch, n, upper);
            else
                lin.LinalgEigh(inBuf.Buffer, wBuf.Buffer, vBuf.Buffer, batch, n);
            var wShape = new int[rank - 1];
            for (int i = 0; i < rank - 2; i++) wShape[i] = input._shape[i];
            wShape[rank - 2] = n;
            var w = DeferTensorResult<float>(backend, wBuf.Buffer, batch * n, wShape);
            wBuf.RelinquishOwnership();
            var v = DeferTensorResult<float>(backend, vBuf.Buffer, batch * n * n, (int[])input._shape.Clone());
            vBuf.RelinquishOwnership();
            return (w, v);
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuEigh", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return (null, null);
        }
        finally
        {
            vBuf.DisposeAfterQueuedUse(backend);
            wBuf.DisposeAfterQueuedUse(backend);
            inBuf.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// GPU exact-shape reduced SVD through the optional extended solver backend. Linalg.Svd does not use it: the kernels work
    /// on A^T A with fixed limits, which loses small singular values and is wrong for small and large entries.
    /// </summary>
    internal (Tensor<float>? U, Tensor<float>? S, Tensor<float>? Vh) TryGpuSvdReduced(
        Tensor<float> input,
        bool fullMatrices)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not IExtendedLinalgBackend lin)
            return (null, null, null);
        int rank = input.Rank;
        if (rank < 2) return (null, null, null);
        int m = input.Shape[rank - 2], n = input.Shape[rank - 1];
        // The first direct specialization is square 4x4; reduced and complete
        // SVD have identical output extents in this regime.
        if (m != 4 || n != 4) return (null, null, null);
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch = checked(batch * input._shape[i]);
        if (batch == 0) return (null, null, null);

        OwnedBuffer inBuf = default, uBuf = default, sBuf = default, vhBuf = default;
        try
        {
            inBuf = GetOrAllocateBuffer(backend, input);
            uBuf = AllocateFullyWrittenOutputBuffer(backend, batch * 16);
            sBuf = AllocateFullyWrittenOutputBuffer(backend, batch * 4);
            vhBuf = AllocateFullyWrittenOutputBuffer(backend, batch * 16);
            lin.LinalgSvdReduced(inBuf.Buffer, uBuf.Buffer, sBuf.Buffer, vhBuf.Buffer, batch, m, n);
            int[] uShape = (int[])input._shape.Clone();
            int[] vhShape = (int[])input._shape.Clone();
            int[] singularShape = new int[rank - 1];
            for (int i = 0; i < rank - 2; i++) singularShape[i] = input._shape[i];
            singularShape[rank - 2] = 4;
            var u = DeferTensorResult<float>(backend, uBuf.Buffer, batch * 16, uShape);
            uBuf.RelinquishOwnership();
            var s = DeferTensorResult<float>(backend, sBuf.Buffer, batch * 4, singularShape);
            sBuf.RelinquishOwnership();
            var vh = DeferTensorResult<float>(backend, vhBuf.Buffer, batch * 16, vhShape);
            vhBuf.RelinquishOwnership();
            return (u, s, vh);
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuSvdReduced", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return (null, null, null);
        }
        finally
        {
            vhBuf.DisposeAfterQueuedUse(backend);
            sBuf.DisposeAfterQueuedUse(backend);
            uBuf.DisposeAfterQueuedUse(backend);
            inBuf.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>GPU exact-shape LU solve for one vector RHS per 4x4 factor.</summary>
    internal Tensor<float>? TryGpuLuSolve(
        Tensor<float> lu,
        Tensor<int> pivots,
        Tensor<float> rhs)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not IExtendedLinalgBackend lin)
            return null;
        int rank = lu.Rank;
        if (rank < 2 || lu.Shape[rank - 2] != 4 || lu.Shape[rank - 1] != 4)
            return null;
        bool vector = rhs.Rank == rank - 1;
        if (!vector || rhs.Shape[rhs.Rank - 1] != 4) return null;
        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch = checked(batch * lu._shape[i]);
        if (batch == 0 || pivots.Length != batch * 4 || rhs.Length != batch * 4) return null;

        OwnedBuffer luBuf = default, rhsBuf = default, pivBuf = default, outBuf = default;
        try
        {
            luBuf = GetOrAllocateBuffer(backend, lu);
            rhsBuf = GetOrAllocateBuffer(backend, rhs);
            pivBuf = UploadInt32(backend, pivots);
            outBuf = AllocateFullyWrittenOutputBuffer(backend, rhs.Length);
            lin.LinalgLuSolve(luBuf.Buffer, pivBuf.Buffer, rhsBuf.Buffer, outBuf.Buffer,
                batch, 4, 1, rhsIsVector: true);
            var result = DeferTensorResult<float>(backend, outBuf.Buffer, rhs.Length, (int[])rhs._shape.Clone());
            outBuf.RelinquishOwnership();
            return result;
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuLuSolve", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
        finally
        {
            outBuf.DisposeAfterQueuedUse(backend);
            pivBuf.DisposeAfterQueuedUse(backend);
            rhsBuf.DisposeAfterQueuedUse(backend);
            luBuf.DisposeAfterQueuedUse(backend);
        }
    }

    // ── Small helpers specific to linalg buffer plumbing ────────────────────

    /// <summary>Exact-shape lower LDL factorization through direct PTX.</summary>
    internal (Tensor<float>? LD, Tensor<int>? Pivots) TryGpuLdlFactor(
        Tensor<float> input, bool upper)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not IExtendedLinalgBackend lin)
            return (null, null);
        int rank = input.Rank;
        if (rank < 2 || input.Shape[rank - 2] != 4 || input.Shape[rank - 1] != 4)
            return (null, null);
        int batch = Batch4x4(input);
        if (batch == 0) return (null, null);
        OwnedBuffer inputBuffer = default, pivotBuffer = default, outputBuffer = default;
        try
        {
            inputBuffer = GetOrAllocateBuffer(backend, input);
            pivotBuffer = AllocateInt32Buffer(backend, batch * 4);
            outputBuffer = AllocateOutputBuffer(backend, batch * 16);
            lin.LinalgLdlFactor(inputBuffer.Buffer, outputBuffer.Buffer, pivotBuffer.Buffer,
                batch, 4, upper);
            var ld = DeferTensorResult<float>(backend, outputBuffer.Buffer, batch * 16, (int[])input._shape.Clone());
            outputBuffer.RelinquishOwnership();
            int[] pivots = DownloadInt32(backend, pivotBuffer.Buffer, batch * 4);
            int[] pivotShape = new int[rank - 1];
            for (int i = 0; i < rank - 2; i++) pivotShape[i] = input._shape[i];
            pivotShape[rank - 2] = 4;
            return (ld, new Tensor<int>(pivots, pivotShape));
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuLdlFactor", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return (null, null);
        }
        finally
        {
            outputBuffer.DisposeAfterQueuedUse(backend);
            pivotBuffer.DisposeAfterQueuedUse(backend);
            inputBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>Exact-shape lower LDL vector solve through direct PTX.</summary>
    internal Tensor<float>? TryGpuLdlSolve(
        Tensor<float> ld, Tensor<int> pivots, Tensor<float> rhs, bool upper)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not IExtendedLinalgBackend lin)
            return null;
        int rank = ld.Rank;
        int batch = Batch4x4(ld);
        if (batch == 0 || rhs.Rank != rank - 1 || rhs.Shape[rhs.Rank - 1] != 4 ||
            pivots.Length != batch * 4 || rhs.Length != batch * 4)
            return null;
        OwnedBuffer ldBuffer = default, rhsBuffer = default, pivotBuffer = default, outputBuffer = default;
        try
        {
            ldBuffer = GetOrAllocateBuffer(backend, ld);
            rhsBuffer = GetOrAllocateBuffer(backend, rhs);
            pivotBuffer = UploadInt32(backend, pivots);
            outputBuffer = AllocateFullyWrittenOutputBuffer(backend, batch * 4);
            lin.LinalgLdlSolve(ldBuffer.Buffer, pivotBuffer.Buffer, rhsBuffer.Buffer,
                outputBuffer.Buffer, batch, 4, upper, rhsIsVector: true);
            var output = DeferTensorResult<float>(backend, outputBuffer.Buffer, batch * 4, (int[])rhs._shape.Clone());
            outputBuffer.RelinquishOwnership();
            return output;
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuLdlSolve", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
        finally
        {
            outputBuffer.DisposeAfterQueuedUse(backend);
            pivotBuffer.DisposeAfterQueuedUse(backend);
            rhsBuffer.DisposeAfterQueuedUse(backend);
            ldBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>Fused exact-shape general vector solve, optionally returning info.</summary>
    internal (Tensor<float>? Solution, Tensor<int>? Info) TryGpuSolveVector(
        Tensor<float> input, Tensor<float> rhs)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not IExtendedLinalgBackend lin)
            return (null, null);
        int rank = input.Rank;
        int batch = Batch4x4(input);
        if (batch == 0 || rhs.Rank != rank - 1 || rhs.Shape[rhs.Rank - 1] != 4 ||
            rhs.Length != batch * 4)
            return (null, null);
        OwnedBuffer inputBuffer = default, rhsBuffer = default, infoBuffer = default, outputBuffer = default;
        try
        {
            inputBuffer = GetOrAllocateBuffer(backend, input);
            rhsBuffer = GetOrAllocateBuffer(backend, rhs);
            infoBuffer = AllocateInt32Buffer(backend, batch);
            outputBuffer = AllocateFullyWrittenOutputBuffer(backend, batch * 4);
            lin.LinalgSolveVector(inputBuffer.Buffer, rhsBuffer.Buffer, outputBuffer.Buffer,
                infoBuffer.Buffer, batch, 4);
            var output = DeferTensorResult<float>(backend, outputBuffer.Buffer, batch * 4, (int[])rhs._shape.Clone());
            outputBuffer.RelinquishOwnership();
            return (output, BuildInfoTensor(input._shape, DownloadInt32(backend, infoBuffer.Buffer, batch)));
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuSolveVector", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return (null, null);
        }
        finally
        {
            outputBuffer.DisposeAfterQueuedUse(backend);
            infoBuffer.DisposeAfterQueuedUse(backend);
            rhsBuffer.DisposeAfterQueuedUse(backend);
            inputBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>Exact-shape non-unit triangular vector solve through direct PTX.</summary>
    internal Tensor<float>? TryGpuTriangularSolveVector(
        Tensor<float> input, Tensor<float> rhs, bool upper, bool unitDiagonal)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not IExtendedLinalgBackend lin)
            return null;
        int rank = input.Rank;
        int batch = Batch4x4(input);
        if (batch == 0 || rhs.Rank != rank - 1 || rhs.Shape[rhs.Rank - 1] != 4 ||
            rhs.Length != batch * 4)
            return null;
        OwnedBuffer inputBuffer = default, rhsBuffer = default, outputBuffer = default;
        try
        {
            inputBuffer = GetOrAllocateBuffer(backend, input);
            rhsBuffer = GetOrAllocateBuffer(backend, rhs);
            outputBuffer = AllocateFullyWrittenOutputBuffer(backend, batch * 4);
            lin.LinalgTriangularSolveVector(inputBuffer.Buffer, rhsBuffer.Buffer,
                outputBuffer.Buffer, batch, 4, upper, unitDiagonal);
            var output = DeferTensorResult<float>(backend, outputBuffer.Buffer, batch * 4, (int[])rhs._shape.Clone());
            outputBuffer.RelinquishOwnership();
            return output;
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuTriangularSolveVector", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
        finally
        {
            outputBuffer.DisposeAfterQueuedUse(backend);
            rhsBuffer.DisposeAfterQueuedUse(backend);
            inputBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>Fused lower-Cholesky gradient specialization.</summary>
    internal Tensor<float>? TryGpuCholeskyBackwardLower(
        Tensor<float> factor, Tensor<float> gradOutput)
    {
        using var __gpuOp = EnterGpuOp();
        if (!SameExactMatrix4x4Shape(factor, gradOutput, out int batch) ||
            !TryGetBackend(out var backend) || backend is not IExtendedLinalgBackend lin)
            return null;
        OwnedBuffer factorBuffer = default, gradBuffer = default, outputBuffer = default;
        try
        {
            factorBuffer = GetOrAllocateBuffer(backend, factor);
            gradBuffer = GetOrAllocateBuffer(backend, gradOutput);
            outputBuffer = AllocateOutputBuffer(backend, batch * 16);
            lin.LinalgCholeskyBackwardLower(factorBuffer.Buffer, gradBuffer.Buffer,
                outputBuffer.Buffer, batch, 4);
            var output = DeferTensorResult<float>(backend, outputBuffer.Buffer, batch * 16, (int[])factor._shape.Clone());
            outputBuffer.RelinquishOwnership();
            return output;
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuCholeskyBackwardLower", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return null;
        }
        finally
        {
            outputBuffer.DisposeAfterQueuedUse(backend);
            gradBuffer.DisposeAfterQueuedUse(backend);
            factorBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>Fused exact-shape vector-solve gradient specialization.</summary>
    internal (Tensor<float>? GradInput, Tensor<float>? GradRhs) TryGpuSolveBackwardVector(
        Tensor<float> input, Tensor<float> solution, Tensor<float> gradOutput)
    {
        using var __gpuOp = EnterGpuOp();
        int rank = input.Rank;
        int batch = Batch4x4(input);
        if (batch == 0 || solution.Rank != rank - 1 || gradOutput.Rank != rank - 1 ||
            solution.Length != batch * 4 || gradOutput.Length != batch * 4 ||
            !TryGetBackend(out var backend) || backend is not IExtendedLinalgBackend lin)
            return (null, null);
        OwnedBuffer inputBuffer = default, solutionBuffer = default, gradBuffer = default, gradInputBuffer = default, gradRhsBuffer = default;
        try
        {
            inputBuffer = GetOrAllocateBuffer(backend, input);
            solutionBuffer = GetOrAllocateBuffer(backend, solution);
            gradBuffer = GetOrAllocateBuffer(backend, gradOutput);
            gradInputBuffer = AllocateFullyWrittenOutputBuffer(backend, batch * 16);
            gradRhsBuffer = AllocateFullyWrittenOutputBuffer(backend, batch * 4);
            lin.LinalgSolveBackwardVector(inputBuffer.Buffer, solutionBuffer.Buffer,
                gradBuffer.Buffer, gradInputBuffer.Buffer, gradRhsBuffer.Buffer, batch, 4);
            var gradInput = DeferTensorResult<float>(backend, gradInputBuffer.Buffer, batch * 16, (int[])input._shape.Clone());
            gradInputBuffer.RelinquishOwnership();
            var gradRhs = DeferTensorResult<float>(backend, gradRhsBuffer.Buffer, batch * 4, (int[])solution._shape.Clone());
            gradRhsBuffer.RelinquishOwnership();
            return (gradInput, gradRhs);
        }
        catch (NotSupportedException capabilityGap)
        {
            GpuLaunchProbe.OnFallback("TryGpuSolveBackwardVector", capabilityGap);
            if (ThrowOnGpuKernelFallback) throw;
            return (null, null);
        }
        finally
        {
            gradRhsBuffer.DisposeAfterQueuedUse(backend);
            gradInputBuffer.DisposeAfterQueuedUse(backend);
            gradBuffer.DisposeAfterQueuedUse(backend);
            solutionBuffer.DisposeAfterQueuedUse(backend);
            inputBuffer.DisposeAfterQueuedUse(backend);
        }
    }

    private static int Batch4x4(Tensor<float> input)
    {
        if (input.Rank < 2 || input.Shape[input.Rank - 2] != 4 || input.Shape[input.Rank - 1] != 4)
            return 0;
        int batch = 1;
        for (int i = 0; i < input.Rank - 2; i++) batch = checked(batch * input._shape[i]);
        return batch;
    }

    private static bool SameExactMatrix4x4Shape(
        Tensor<float> left, Tensor<float> right, out int batch)
    {
        batch = Batch4x4(left);
        if (batch == 0 || left.Rank != right.Rank || left.Length != right.Length) return false;
        for (int i = 0; i < left.Rank; i++) if (left.Shape[i] != right.Shape[i]) return false;
        return true;
    }

    private static OwnedBuffer UploadInt32(IDirectGpuBackend backend, Tensor<int> values)
    {
        float[] bits = new float[values.Length];
        Buffer.BlockCopy(ReadOnlyKernelArray.Of(values.ReadFlattened()), 0, bits, 0, values.Length * sizeof(int));
        return new OwnedBuffer(backend.AllocateBuffer(bits), ownsBuffer: true);
    }

    private static OwnedBuffer AllocateInt32Buffer(IDirectGpuBackend backend, int count)
    {
        // Int32 buffers use 4 bytes per element — same as float, so reuse a
        // zero-filled transient scratch buffer instead of allocating a host
        // float[] and uploading zeros over PCIe.
        return AllocateTransientScratch(backend, Math.Max(1, count), fullyWritten: false);
    }

    private static int[] DownloadInt32(IDirectGpuBackend backend, IGpuBuffer buffer, int count)
    {
        if (count <= 0) return Array.Empty<int>();
        // Read as float[] and bit-cast to int32. Guaranteed safe since we
        // allocated the buffer as 4-byte slots and kernels wrote int32.
        var asFloat = backend.DownloadBuffer(buffer);
        var result = new int[count];
        Buffer.BlockCopy(asFloat, 0, result, 0, count * sizeof(int));
        return result;
    }

    private static Tensor<int> BuildInfoTensor(int[] inputShape, int[] infoArr)
    {
        int rank = inputShape.Length;
        var shape = rank > 2 ? new int[rank - 2] : new[] { 1 };
        if (rank > 2) for (int i = 0; i < rank - 2; i++) shape[i] = inputShape[i];
        var t = new Tensor<int>(shape);
        Array.Copy(infoArr, t.GetDataArray(), Math.Min(infoArr.Length, t.Length));
        return t;
    }
}
