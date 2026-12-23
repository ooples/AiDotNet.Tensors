using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;

/// <summary>Hardware families are deliberately separate tuning domains.</summary>
internal enum DirectPtxArchitectureFamily
{
    Unsupported,
    Ampere,
    Ada,
    Hopper,
    Blackwell
}

internal static class DirectPtxArchitecture
{
    private static bool IsGa102Sm86(int major, int minor) =>
        (major, minor) == (8, 6);

    internal static DirectPtxArchitectureFamily Classify(int major, int minor) => (major, minor) switch
    {
        (8, 9) => DirectPtxArchitectureFamily.Ada,
        (8, _) => DirectPtxArchitectureFamily.Ampere,
        (9, _) => DirectPtxArchitectureFamily.Hopper,
        (>= 10, _) => DirectPtxArchitectureFamily.Blackwell,
        _ => DirectPtxArchitectureFamily.Unsupported
    };

    /// <summary>
    /// Devices the kernel conveyor (verify, release, bench: #890) develops specs on: Turing (SM75) and later, where the
    /// affine emitters' PTX is verified against its fp64 oracle (all 13 catalog kernels on a GTX 1660 Ti, SM75). This is a
    /// development gate, not a promotion: which generated kernel ships on an architecture is still decided by that
    /// architecture's own release evidence (competitor and limiter), and the hand-written kernels keep their GA102 gates.
    /// </summary>
    internal static bool HasCodegenConveyor(int major, int minor) =>
        major > 7 || (major == 7 && minor >= 5);

    /// <summary>
    /// Architectures a declared program may serve a PRODUCTION call on: the ones whose own release evidence has been
    /// taken. <see cref="HasCodegenConveyor"/> is the development gate its own documentation says it is, and using it
    /// to route production let a lowered program launch wherever ptxas accepted it -- docs/CODEGEN_MULTI_ARCH_VALIDATION.md
    /// is explicit that the SM80/86/89/90 matrix is assembly portability evidence only and that "the
    /// second-architecture performance gate is external and remains unsatisfied".
    ///
    /// The default set is the two lanes the repository documents as physical: SM75, where
    /// <see cref="HasCodegenConveyor"/> records all 13 catalog kernels verified against their fp64 oracle, and GA102
    /// SM86, the primary Ampere lane that runs correctness, head-to-head, autotune, competitor, limiter and release
    /// evidence. Anywhere else the hand-written kernels serve the call, which is the same outcome as a decline.
    ///
    /// A lane that has its own evidence widens the set with AIDOTNET_DECLARED_KERNELS_ARCH, a comma-separated list of
    /// compute capabilities ("86,90") or "all". This is the same shape as
    /// <see cref="HasValidatedOnlineAttention"/>: an architecture supplies its own measurement instead of inheriting
    /// another family's.
    /// </summary>
    internal static bool HasReleasedCodegenKernels(int major, int minor)
    {
        if (!HasCodegenConveyor(major, minor)) return false;
        var released = s_releasedCodegenArchitectures;
        if (released is null) return (major, minor) is (7, 5) || IsGa102Sm86(major, minor);
        return released.Count == 0 || released.Contains(major * 10 + minor);
    }

    // Null when CudaBackendOptions.DeclaredKernelArchitectures is unset (the documented lanes); empty for "all";
    // otherwise the capabilities it lists. Parsed once per configured value, so a later set takes effect.
    private static System.Tuple<string?, HashSet<int>?>? s_releasedCodegenCache;

    private static HashSet<int>? s_releasedCodegenArchitectures
    {
        get
        {
            string? configured = AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.DeclaredKernelArchitectures;
            var cached = System.Threading.Volatile.Read(ref s_releasedCodegenCache);
            if (cached is not null && string.Equals(cached.Item1, configured, StringComparison.Ordinal)) return cached.Item2;
            var parsed = ParseReleasedArchitectures(configured);
            System.Threading.Volatile.Write(ref s_releasedCodegenCache, System.Tuple.Create(configured, parsed));
            return parsed;
        }
    }

    private static HashSet<int>? ParseReleasedArchitectures(string? configured)
    {
        // Not string.IsNullOrWhiteSpace: net471's overload carries no NotNullWhen annotation, so the flow analysis
        // does not learn that configured is non-null afterwards.
        if (configured is null) return null;
        string trimmed = configured.Trim();
        if (trimmed.Length == 0) return null;
        if (string.Equals(trimmed, "all", StringComparison.OrdinalIgnoreCase)) return new HashSet<int>();
        var set = new HashSet<int>();
        foreach (string part in configured.Split(','))
            if (int.TryParse(part.Trim(), System.Globalization.NumberStyles.Integer,
                    System.Globalization.CultureInfo.InvariantCulture, out int capability) && capability > 0)
                set.Add(capability);
        // An unparseable value is not "every architecture": fall back to the documented lanes.
        return set.Count == 0 ? null : set;
    }

    /// <summary>
    /// The checked-in asynchronous attention implementation is an Ampere
    /// specialization. Other families must supply and benchmark their own
    /// implementation instead of silently inheriting Ampere's tuning.
    /// </summary>
    internal static bool HasValidatedOnlineAttention(int major, int minor) =>
        IsGa102Sm86(major, minor);

    /// <summary>
    /// The first QKV/RoPE/cache specialization is measured and promoted only
    /// on GA102/SM86. Other Ampere variants remain independent tuning domains.
    /// </summary>
    internal static bool HasValidatedQkvRopeCache(int major, int minor) =>
        IsGa102Sm86(major, minor);

    /// <summary>The first vision-family specializations are emitted only for GA102/SM86.</summary>
    internal static bool HasValidatedVision(int major, int minor) =>
        IsGa102Sm86(major, minor);

    /// <summary>
    /// The first stochastic specialization is deliberately limited to the
    /// exact SM for which its launch/resource contract was authored. It stays
    /// behind an experimental gate until correctness, performance, and Nsight
    /// evidence promote it.
    /// </summary>
    internal static bool HasExperimentalRngDropout(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The checked-in FP32 row-sum reduction specialization is measured and
    /// promoted only on GA10x/SM86. Other Ampere variants (SM80, SM87) are
    /// independent tuning domains and must supply and benchmark their own
    /// specialization rather than silently inheriting SM86's launch geometry.
    /// </summary>
    internal static bool HasValidatedRowReduction(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The capsule-squash specialization (#833) targets GA10x/SM86, the architecture every other checked-in family is
    /// measured on. It is not yet measured there: dispatch also requires the capsule gate and promotion.
    /// </summary>
    internal static bool HasValidatedCapsuleSquash(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The checked-in embedding-gather specialization is measured only on
    /// GA102/SM86. Admitting the whole Ampere family would run PTX that was
    /// never validated on SM80/SM87, so this pins the exact pair.
    /// </summary>
    internal static bool HasValidatedGather(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The FP32 CSR SpMM specialization (issue #852) is measured only on GA102/SM86; other architectures fail closed
    /// to the NVRTC sparse kernels.
    /// </summary>
    internal static bool HasValidatedCsrSpMM(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The FP32 CSR segmented max / min specialization (issue #852) targets GA102/SM86, the CSR SpMM family's
    /// architecture. It is assembled and resource-checked offline for sm_86 but has not run on a device yet, so it is
    /// admitted for driver tests only and never dispatched; other architectures fail closed to the NVRTC kernels.
    /// </summary>
    internal static bool HasTargetedCsrSegmentedReduce(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The index-select specialization is measured only on GA102/SM86. It is a
    /// separate predicate from the gather one because the two ops have
    /// different index dtypes and are promoted independently.
    /// </summary>
    internal static bool HasValidatedIndexSelect(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The per-sample FP32 MSE-loss specialization is measured only on
    /// GA102/SM86. Admitting the whole Ampere family would run PTX that was
    /// never validated on SM80/SM87, so this pins the exact pair.
    /// </summary>
    internal static bool HasValidatedMseLoss(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The loss-gradient specializations are measured only on GA102/SM86.
    /// Gradients feed training, so an unvalidated architecture silently
    /// changing rounding is worse here than in a forward-only kernel.
    /// </summary>
    internal static bool HasValidatedLossBackward(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The narrowing FP32-to-FP16 cast specialization is measured only on
    /// GA102/SM86, matching its widening mirror.
    /// </summary>
    internal static bool HasValidatedCastFp16(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The widening FP16-to-FP32 cast specialization is measured only on
    /// GA102/SM86. Admitting the whole Ampere family would run PTX that was
    /// never validated on SM80/SM87, so this pins the exact pair.
    /// </summary>
    internal static bool HasValidatedCastFp32(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The shared-tile 2D transpose specialization is measured only on
    /// GA102/SM86. Shared-memory bank behaviour and the occupancy the tile
    /// budget assumes are per-SM properties, so other Ampere variants stay
    /// independent tuning domains.
    /// </summary>
    internal static bool HasValidatedTranspose2D(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The fused SGD-momentum specialization is measured only on GA102/SM86.
    /// Admitting the whole Ampere family would run PTX that was never validated
    /// on SM80/SM87, so this pins the exact pair.
    /// </summary>
    internal static bool HasValidatedSgdMomentum(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The Adam update specialization is measured only on GA102/SM86. It mutates
    /// parameters in place, so an unvalidated architecture would corrupt training
    /// state rather than just returning a wrong value.
    /// </summary>
    internal static bool HasValidatedAdamUpdate(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The first global-average-pool candidate is emitted only for the exact
    /// GA102/SM86 validation domain. Other Ampere devices are separate tuning
    /// and admission domains and must not inherit this specialization.
    /// </summary>
    internal static bool HasValidatedGlobalAvgPool(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The warp-per-plane global max-pool specialization is measured only on
    /// GA102/SM86, matching its average-pool sibling.
    /// </summary>
    internal static bool HasValidatedGlobalMaxPool(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The register-resident 4x4 Cholesky experiment is deliberately isolated
    /// to GA102/SM86 while correctness, resource, and timing evidence is
    /// collected independently for every architecture family. Admission here
    /// is not a promotion or performance-validation claim.
    /// </summary>
    internal static bool IsCholesky4x4ExperimentArchitecture(int major, int minor) =>
        (major, minor) == (8, 6);

    internal static bool IsSolver4x4ExperimentArchitecture(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The issue-#846 recurrent specialization is validated only on exact
    /// GA102/SM86. Other architectures remain separate tuning domains.
    /// </summary>
    internal static bool HasValidatedRgLruScan(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The checked-in softmax-family specializations (issue #840) are measured and
    /// promoted only on GA10x/SM86. Other architectures fail closed to the established
    /// backend rather than inheriting Ampere's tuning.
    /// </summary>
    internal static bool HasValidatedSoftmax(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The checked-in FP32 row-softmax specialization is measured and promoted
    /// only on GA10x/SM86. Other Ampere variants (SM80, SM87) are independent
    /// tuning domains and must supply and benchmark their own specialization
    /// rather than silently inheriting SM86's launch geometry.
    /// </summary>
    internal static bool HasValidatedRowSoftmax(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The first interleaved complex-multiply candidate is admitted only for
    /// the exact GA102/SM86 validation domain.
    /// </summary>
    internal static bool HasValidatedComplexMultiply(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The complex conjugate and magnitude specializations are measured only on
    /// GA102/SM86, matching their complex-multiply sibling.
    /// </summary>
    internal static bool HasValidatedComplexUnary(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The issue-#850 spectral/audio transform layer (FFT, STFT, mel, resample,
    /// and the vocoder/pooling kernels) is measured only on GA102/SM86. It owns
    /// its own predicate rather than borrowing the complex-unary one so the two
    /// families can be promoted, or held back, independently.
    /// </summary>
    internal static bool HasValidatedSpectral(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The fused-linear + GELU decode specializations are measured and promoted
    /// only on GA10x/SM86. Other Ampere variants (SM80, SM87) are independent
    /// tuning domains and must supply and benchmark their own specialization
    /// rather than silently inheriting SM86's launch geometry.
    /// </summary>
    internal static bool HasValidatedFusedLinear(int major, int minor) =>
        IsGa102Sm86(major, minor);

    /// <summary>
    /// The mixed-precision (FP16 / W8A8) fused-linear decode specializations are
    /// measured and promoted only on GA10x/SM86. Other Ampere variants (SM80,
    /// SM87) are independent tuning domains and must supply and benchmark their
    /// own specialization rather than silently inheriting SM86's launch geometry.
    /// </summary>
    internal static bool HasValidatedMixedLinear(int major, int minor) =>
        IsGa102Sm86(major, minor);

    /// <summary>
    /// The fused residual + bias + LayerNorm + GELU decode specialization is
    /// measured and promoted only on GA10x/SM86. Other Ampere variants (SM80,
    /// SM87) are independent tuning domains and must supply and benchmark their
    /// own specialization rather than silently inheriting SM86's launch geometry.
    /// </summary>
    internal static bool HasValidatedResidualLayerNormGelu(int major, int minor) =>
        IsGa102Sm86(major, minor);

    /// <summary>
    /// The fused gated-GLU (GeGLU / SwiGLU forward and backward) pointwise
    /// specializations are measured and promoted only on GA10x/SM86. Other
    /// Ampere variants (SM80, SM87) are independent tuning domains and must
    /// supply and benchmark their own specialization rather than silently
    /// inheriting SM86's launch geometry.
    /// </summary>
    internal static bool HasValidatedGatedGlu(int major, int minor) =>
        (major, minor) == (8, 6);

    /// <summary>
    /// The quantized (W8A8) decode-linear specialization is measured only on
    /// GA102/SM86, matching the other fused-linear predicates. Admitting the
    /// whole Ampere family would run PTX that was never validated on SM80/SM87.
    /// </summary>
    internal static bool HasValidatedQuantizedLinear(int major, int minor) =>
        IsGa102Sm86(major, minor);

    /// <summary>
    /// Issue #841's first convolution emitter deliberately targets one exact
    /// GA102/SM86 tuning domain. It remains experimental until GPU evidence is
    /// attached; other SMs must use the established backend.
    /// </summary>
    internal static bool HasExperimentalConvolution(int major, int minor) =>
        IsGa102Sm86(major, minor);

    /// <summary>
    /// The checked-in specialized-scientific/hypercomplex/quantum specializations (issue
    /// #854) are measured and promoted only on GA10x/SM86. Other architectures fail closed
    /// to the established backend rather than inheriting Ampere's tuning.
    /// </summary>
    internal static bool HasValidatedScientific(int major, int minor) =>
        IsGa102Sm86(major, minor);
}

internal enum DirectPtxExtentMode
{
    AtLeast,
    Exact
}

[Flags]
internal enum DirectPtxTensorAccess
{
    Read = 1,
    Write = 2,
    ReadWrite = Read | Write
}

/// <summary>A fixed-size rank-four extent that does not allocate on hot paths.</summary>
internal readonly record struct DirectPtxExtent
{
    internal int Rank { get; }
    internal int D0 { get; }
    internal int D1 { get; }
    internal int D2 { get; }
    internal int D3 { get; }

    internal DirectPtxExtent(int d0)
        : this(1, d0, 1, 1, 1) { }

    internal DirectPtxExtent(int d0, int d1)
        : this(2, d0, d1, 1, 1) { }

    internal DirectPtxExtent(int d0, int d1, int d2)
        : this(3, d0, d1, d2, 1) { }

    internal DirectPtxExtent(int d0, int d1, int d2, int d3)
        : this(4, d0, d1, d2, d3) { }

    private DirectPtxExtent(int rank, int d0, int d1, int d2, int d3)
    {
        if (rank is < 1 or > 4) throw new ArgumentOutOfRangeException(nameof(rank));
        if (d0 <= 0 || d1 <= 0 || d2 <= 0 || d3 <= 0)
            throw new ArgumentOutOfRangeException(nameof(d0), "Physical extents must be positive.");
        Rank = rank;
        D0 = d0;
        D1 = d1;
        D2 = d2;
        D3 = d3;
    }

    internal long ElementCount => checked((long)D0 * D1 * D2 * D3);

    public override string ToString() => Rank switch
    {
        1 => $"[{D0}]",
        2 => $"[{D0},{D1}]",
        3 => $"[{D0},{D1},{D2}]",
        _ => $"[{D0},{D1},{D2},{D3}]"
    };
}

/// <summary>
/// Immutable physical ABI for one kernel argument. Logical and physical
/// extents are separate so later padded, packed, ragged, and paged layouts do
/// not need to reintroduce dynamic strides inside the kernel.
/// </summary>
internal readonly record struct DirectPtxTensorContract
{
    internal string Name { get; }
    internal DirectPtxPhysicalType PhysicalType { get; }
    internal DirectPtxPhysicalLayout Layout { get; }
    internal DirectPtxExtent LogicalExtent { get; }
    internal DirectPtxExtent PhysicalExtent { get; }
    internal int AlignmentBytes { get; }
    internal nuint ByteOffset { get; }
    internal DirectPtxTensorAccess Access { get; }
    internal DirectPtxExtentMode ExtentMode { get; }

    internal DirectPtxTensorContract(
        string name,
        DirectPtxPhysicalType physicalType,
        DirectPtxPhysicalLayout layout,
        DirectPtxExtent logicalExtent,
        DirectPtxExtent physicalExtent,
        int alignmentBytes,
        DirectPtxTensorAccess access,
        DirectPtxExtentMode extentMode = DirectPtxExtentMode.AtLeast,
        nuint byteOffset = 0)
    {
        if (string.IsNullOrWhiteSpace(name)) throw new ArgumentException("A tensor ABI name is required.", nameof(name));
        if (alignmentBytes <= 0 || (alignmentBytes & (alignmentBytes - 1)) != 0)
            throw new ArgumentOutOfRangeException(nameof(alignmentBytes), "Alignment must be a power of two.");
        if (physicalExtent.ElementCount < logicalExtent.ElementCount)
            throw new ArgumentException("Physical extent cannot be smaller than logical extent.", nameof(physicalExtent));
        if (byteOffset % (nuint)alignmentBytes != 0)
            throw new ArgumentOutOfRangeException(
                nameof(byteOffset), "Byte offset must be a multiple of the required alignment.");
        int elementBytes = ElementSize(physicalType);
        if (byteOffset % (nuint)elementBytes != 0)
            throw new ArgumentOutOfRangeException(
                nameof(byteOffset), "Byte offset must be a multiple of the tensor element size.");
        Name = name;
        PhysicalType = physicalType;
        Layout = layout;
        LogicalExtent = logicalExtent;
        PhysicalExtent = physicalExtent;
        AlignmentBytes = alignmentBytes;
        ByteOffset = byteOffset;
        Access = access;
        ExtentMode = extentMode;
    }

    internal nuint RequiredBytes => checked((nuint)PhysicalExtent.ElementCount * (nuint)ElementBytes);
    internal int ElementBytes => ElementSize(PhysicalType);

    private static int ElementSize(DirectPtxPhysicalType physicalType) => physicalType switch
    {
        DirectPtxPhysicalType.Int8 or DirectPtxPhysicalType.UInt8 => 1,
        DirectPtxPhysicalType.Float16 or DirectPtxPhysicalType.BFloat16 => 2,
        DirectPtxPhysicalType.Float32 => 4,
        DirectPtxPhysicalType.Int32 => 4,
        DirectPtxPhysicalType.Float64 => 8,
        _ => throw new ArgumentOutOfRangeException(nameof(physicalType))
    };
}

internal readonly record struct DirectPtxResourceBudget(
    int MaxRegistersPerThread,
    int MaxStaticSharedBytes,
    int MaxLocalBytesPerThread,
    int MinBlocksPerMultiprocessor,
    int MeasuredRegistersPerThread = 0)
{
    // NVIDIA allocates registers in 256-register warp quanta. For a full
    // 32-thread warp, one occupancy bucket is therefore eight registers per
    // thread. Keep measured baselines inside their current bucket: harmless
    // driver/JIT variation within the bucket passes, while a change that can
    // affect occupancy still trips the release gate.
    private const int RegistersPerThreadAllocationQuantum = 256 / 32;

    internal static DirectPtxResourceBudget FromDriverMeasurement(
        int measuredRegistersPerThread,
        int maxStaticSharedBytes,
        int maxLocalBytesPerThread,
        int minBlocksPerMultiprocessor)
    {
        if (measuredRegistersPerThread <= 0)
            throw new ArgumentOutOfRangeException(nameof(measuredRegistersPerThread));
        int maxRegistersPerThread = checked(
            ((measuredRegistersPerThread + RegistersPerThreadAllocationQuantum - 1) /
             RegistersPerThreadAllocationQuantum) * RegistersPerThreadAllocationQuantum);
        return new DirectPtxResourceBudget(
            maxRegistersPerThread,
            maxStaticSharedBytes,
            maxLocalBytesPerThread,
            minBlocksPerMultiprocessor,
            measuredRegistersPerThread);
    }

    /// <summary>
    /// Derives the per-thread register ceiling from THIS device's register file so the
    /// kernel's occupancy intent (<see cref="MinBlocksPerMultiprocessor"/> blocks of
    /// <paramref name="blockThreads"/> threads) is enforced against real hardware rather
    /// than a literal. Returns <see cref="int.MaxValue"/> when the driver reports no
    /// register capacity, in which case only an explicit design cap applies.
    /// </summary>
    internal static int DeriveRegisterCeiling(
        DirectPtxFunctionInfo info, int blockThreads, int minBlocksPerMultiprocessor)
    {
        int ceiling = int.MaxValue;
        if (blockThreads > 0 && minBlocksPerMultiprocessor > 0 &&
            info.MaxRegistersPerMultiprocessor > 0)
            ceiling = Math.Min(ceiling,
                info.MaxRegistersPerMultiprocessor / (minBlocksPerMultiprocessor * blockThreads));
        if (blockThreads > 0 && info.MaxRegistersPerBlock > 0)
            ceiling = Math.Min(ceiling, info.MaxRegistersPerBlock / blockThreads);
        return ceiling;
    }

    internal void Validate(
        string kernelName,
        DirectPtxFunctionInfo info,
        int blockThreads,
        int activeBlocksPerMultiprocessor)
    {
        if (info.LocalBytesPerThread > MaxLocalBytesPerThread)
            throw new InvalidOperationException(
                $"Direct PTX kernel '{kernelName}' has {info.LocalBytesPerThread} local bytes/thread; budget is {MaxLocalBytesPerThread}.");

        // The register ceiling scales with the device register file. An explicit
        // MaxRegistersPerThread (when > 0) tightens it further as a design guard.
        int deviceCeiling = DeriveRegisterCeiling(info, blockThreads, MinBlocksPerMultiprocessor);
        int explicitCeiling = MaxRegistersPerThread > 0 ? MaxRegistersPerThread : int.MaxValue;
        int effectiveCeiling = Math.Min(deviceCeiling, explicitCeiling);
        if (effectiveCeiling != int.MaxValue && info.RegistersPerThread > effectiveCeiling)
            throw new InvalidOperationException(
                $"Direct PTX kernel '{kernelName}' uses {info.RegistersPerThread} registers/thread; " +
                $"ceiling is {effectiveCeiling} (device {info.MaxRegistersPerMultiprocessor} regs/SM, " +
                $"{info.MaxRegistersPerBlock} regs/block; target {MinBlocksPerMultiprocessor} blocks x " +
                $"{blockThreads} threads" +
                (MaxRegistersPerThread > 0 ? $"; design cap {MaxRegistersPerThread}" : "") + ").");

        if (info.StaticSharedBytes > MaxStaticSharedBytes)
            throw new InvalidOperationException(
                $"Direct PTX kernel '{kernelName}' uses {info.StaticSharedBytes} static shared bytes; budget is {MaxStaticSharedBytes}.");
        if (blockThreads > info.MaxThreadsPerBlock)
            throw new InvalidOperationException(
                $"Direct PTX kernel '{kernelName}' requests {blockThreads} threads but the JIT limit is {info.MaxThreadsPerBlock}.");
        if (activeBlocksPerMultiprocessor < MinBlocksPerMultiprocessor)
            throw new InvalidOperationException(
                $"Direct PTX kernel '{kernelName}' admits only {activeBlocksPerMultiprocessor} blocks/SM; budget requires {MinBlocksPerMultiprocessor}.");
    }
}

/// <summary>Versioned, inspectable contract shipped with every direct kernel.</summary>
internal sealed record DirectPtxKernelBlueprint(
    string Operation,
    int Version,
    DirectPtxArchitectureFamily Architecture,
    string Variant,
    IReadOnlyList<DirectPtxTensorContract> Tensors,
    DirectPtxResourceBudget ResourceBudget,
    IReadOnlyDictionary<string, string> Semantics)
{
    internal string Id => $"{Operation}-v{Version}-{Architecture}-{Variant}";
}

/// <summary>JIT resource report plus a content identity for the exact PTX.</summary>
internal sealed record DirectPtxKernelAudit(
    string BlueprintId,
    string DeviceFingerprint,
    string PtxSha256,
    DirectPtxFunctionInfo Function,
    int BlockThreads,
    int ActiveBlocksPerMultiprocessor,
    string JitInfoLog,
    DateTime RecordedAtUtc,
    DirectPtxModuleImageKind ImageKind = DirectPtxModuleImageKind.DriverLinkedCubin,
    string CubinSha256 = "",
    string CubinSourceKey = "",
    string? CubinPath = null)
{
    internal static DirectPtxKernelAudit Create(
        DirectPtxKernelBlueprint blueprint,
        string deviceFingerprint,
        string ptx,
        DirectPtxFunctionInfo function,
        int blockThreads,
        int activeBlocksPerMultiprocessor,
        DirectPtxModule module)
    {
        PtxCompat.ThrowIfNull(module, nameof(module));
        string hash = DirectPtxCubinArtifactCache.ComputePtxSha256(ptx);
        return new DirectPtxKernelAudit(
            blueprint.Id, deviceFingerprint, hash, function, blockThreads,
            activeBlocksPerMultiprocessor, module.JitInfoLog, DateTime.UtcNow,
            module.ImageKind, module.CubinSha256, module.CubinSourceKey,
            module.CubinPath);
    }

    private static readonly JsonSerializerOptions s_jsonIndented = new() { WriteIndented = true };

    internal string ToJson() => JsonSerializer.Serialize(this, s_jsonIndented);
}

/// <summary>
/// Optional Nsight Compute evidence. Driver-reported local size remains the
/// runtime gate; release evidence additionally requires executed spill and
/// local-memory counters to be zero.
/// </summary>
internal sealed record DirectPtxProfilerEvidence(
    long RegisterSpillInstructions,
    long LocalLoadInstructions,
    long LocalStoreInstructions,
    long LocalLoadRequests,
    long LocalStoreRequests,
    int ObservedMetricGroups,
    string Source)
{
    internal bool ProvesZeroExecutedSpills =>
        ObservedMetricGroups == 5 &&
        RegisterSpillInstructions == 0 && LocalLoadInstructions == 0 &&
        LocalStoreInstructions == 0 && LocalLoadRequests == 0 &&
        LocalStoreRequests == 0;

    internal static DirectPtxProfilerEvidence FromNcuCsv(string path)
    {
        PtxCompat.ThrowIfNullOrWhiteSpace(path, nameof(path));
        var values = new Dictionary<string, long>(StringComparer.Ordinal);
        var rowList = new List<string[]>();
        foreach (string line in File.ReadLines(path))
            rowList.Add(ParseCsvLine(line));

        // Current Nsight Compute raw CSV is column-oriented: metric names are
        // headers and every following data row is a kernel launch. Preserve
        // support for the older row-oriented export below as well.
        var metricCols = new List<int>();
        for (int rowIndex = 0; rowIndex < rowList.Count; rowIndex++)
        {
            string[] header = rowList[rowIndex];
            metricCols.Clear();
            for (int ci = 0; ci < header.Length; ci++)
                if (IsSpillMetric(header[ci].Trim())) metricCols.Add(ci);
            if (metricCols.Count == 0) continue;

            int nextHeader = rowIndex + 1;
            while (nextHeader < rowList.Count && !RowHasSpillMetric(rowList[nextHeader]))
            {
                string[] data = rowList[nextHeader];
                for (int mi = 0; mi < metricCols.Count; mi++)
                {
                    int column = metricCols[mi];
                    if (column >= data.Length || !TryParseCounter(data[column], out long value)) continue;
                    string metric = header[column].Trim();
                    values[metric] = checked(PtxCompat.GetValueOrDefault(values, metric) + value);
                }
                nextHeader++;
            }
            rowIndex = nextHeader - 1;
        }

        for (int ri = 0; ri < rowList.Count; ri++)
        {
            string[] cells = rowList[ri];
            for (int i = 0; i < cells.Length; i++)
            {
                string metric = cells[i].Trim();
                if (!IsSpillMetric(metric)) continue;
                for (int valueIndex = cells.Length - 1; valueIndex > i; valueIndex--)
                {
                    if (TryParseCounter(cells[valueIndex], out long value))
                    {
                        values[metric] = checked(PtxCompat.GetValueOrDefault(values, metric) + value);
                        break;
                    }
                }
            }
        }

        static bool RowHasSpillMetric(string[] cells)
        {
            for (int i = 0; i < cells.Length; i++)
                if (IsSpillMetric(cells[i].Trim())) return true;
            return false;
        }

        static bool Matches(string metric, string baseName) =>
            string.Equals(metric, baseName, StringComparison.Ordinal) ||
            (metric.Length > baseName.Length && metric[baseName.Length] == '.' &&
             string.Compare(metric, 0, baseName, 0, baseName.Length, StringComparison.Ordinal) == 0);
        long Get(params string[] names)
        {
            long sum = 0;
            foreach (var pair in values)
            {
                for (int ni = 0; ni < names.Length; ni++)
                {
                    if (Matches(pair.Key, names[ni]))
                    {
                        sum += pair.Value;
                        break;
                    }
                }
            }
            return sum;
        }
        bool Contains(string name)
        {
            foreach (var metric in values.Keys)
                if (Matches(metric, name)) return true;
            return false;
        }
        int observedGroups = 0;
        if (Contains("sass__inst_executed_register_spilling") ||
            Contains("sass__inst_executed_register_spilling_mem_local") ||
            Contains("sass__inst_executed_register_spilling_mem_shared") ||
            Contains("smsp__sass_inst_executed_op_local")) observedGroups++;
        if (Contains("sass__inst_executed_local_loads") ||
            Contains("smsp__sass_inst_executed_op_local_ld")) observedGroups++;
        if (Contains("sass__inst_executed_local_stores") ||
            Contains("smsp__sass_inst_executed_op_local_st")) observedGroups++;
        if (Contains("l1tex__t_requests_pipe_lsu_mem_local_op_ld")) observedGroups++;
        if (Contains("l1tex__t_requests_pipe_lsu_mem_local_op_st")) observedGroups++;
        return new DirectPtxProfilerEvidence(
            Get("sass__inst_executed_register_spilling", "sass__inst_executed_register_spilling_mem_local",
                "sass__inst_executed_register_spilling_mem_shared",
                "smsp__sass_inst_executed_op_local"),
            Get("sass__inst_executed_local_loads", "smsp__sass_inst_executed_op_local_ld"),
            Get("sass__inst_executed_local_stores", "smsp__sass_inst_executed_op_local_st"),
            Get("l1tex__t_requests_pipe_lsu_mem_local_op_ld"),
            Get("l1tex__t_requests_pipe_lsu_mem_local_op_st"),
            observedGroups,
            Path.GetFullPath(path));
    }

    private static bool IsSpillMetric(string value) =>
        value == "sass__inst_executed_register_spilling" ||
        value.StartsWith("sass__inst_executed_register_spilling.", StringComparison.Ordinal) ||
        value == "sass__inst_executed_register_spilling_mem_local" ||
        value.StartsWith("sass__inst_executed_register_spilling_mem_local.", StringComparison.Ordinal) ||
        value == "sass__inst_executed_register_spilling_mem_shared" ||
        value.StartsWith("sass__inst_executed_register_spilling_mem_shared.", StringComparison.Ordinal) ||
        value == "sass__inst_executed_local_loads" ||
        value.StartsWith("sass__inst_executed_local_loads.", StringComparison.Ordinal) ||
        value == "sass__inst_executed_local_stores" ||
        value.StartsWith("sass__inst_executed_local_stores.", StringComparison.Ordinal) ||
        value == "smsp__sass_inst_executed_op_local" ||
        value.StartsWith("smsp__sass_inst_executed_op_local.", StringComparison.Ordinal) ||
        value == "smsp__sass_inst_executed_op_local_ld" ||
        value.StartsWith("smsp__sass_inst_executed_op_local_ld.", StringComparison.Ordinal) ||
        value == "smsp__sass_inst_executed_op_local_st" ||
        value.StartsWith("smsp__sass_inst_executed_op_local_st.", StringComparison.Ordinal) ||
        value == "l1tex__t_requests_pipe_lsu_mem_local_op_ld" ||
        value.StartsWith("l1tex__t_requests_pipe_lsu_mem_local_op_ld.", StringComparison.Ordinal) ||
        value == "l1tex__t_requests_pipe_lsu_mem_local_op_st" ||
        value.StartsWith("l1tex__t_requests_pipe_lsu_mem_local_op_st.", StringComparison.Ordinal);

    private static bool TryParseCounter(string value, out long result)
    {
        string normalized = value.Trim().Replace(",", string.Empty);
        return long.TryParse(normalized, NumberStyles.Integer, CultureInfo.InvariantCulture, out result);
    }

    private static string[] ParseCsvLine(string line)
    {
        var result = new List<string>();
        var value = new StringBuilder();
        bool quoted = false;
        foreach (char c in line)
        {
            if (c == '"') quoted = !quoted;
            else if (c == ',' && !quoted) { result.Add(value.ToString()); value.Clear(); }
            else value.Append(c);
        }
        result.Add(value.ToString());
        return result.ToArray();
    }
}
