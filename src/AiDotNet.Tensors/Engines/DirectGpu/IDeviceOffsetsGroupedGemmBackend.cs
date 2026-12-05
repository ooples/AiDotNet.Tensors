// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// The jagged-rows grouped GEMM of <see cref="IGroupedGemmBackend"/> with its group offsets read on the device, from a
/// float buffer holding integers (the convention plan inputs use for indices). Nothing is read back to the host, so the
/// op can replay inside a captured step whose routing changes every step.
/// </summary>
/// <remarks>Offsets are clamped on the device to a non-decreasing range within [0, M]; a backend validates nothing on
/// the host. A false return means the backend could not run the shape and the caller falls back.
/// <para>Fusion hooks (the compiled-plan gather / activation fusion): a non-null <c>gatherIndices</c> ([m] floats holding
/// row indices into a's <c>aRows</c> rows, clamped on the device) makes row r of a be read from a[gatherIndices[r]], so
/// the gather is never materialized; <c>relu</c> applies ReLU to the forward's output.</para></remarks>
internal interface IDeviceOffsetsGroupedGemmBackend
{
    /// <summary><c>y[r, :] = a[r, :] · op(b[g(r)])</c>; rows past the last offset are zero.</summary>
    bool TryGroupedRowsGemmFloatEnds(IGpuBuffer a, IGpuBuffer b, IGpuBuffer y, IGpuBuffer floatEnds, int groups,
        int m, int n, int k, bool transposeB, IGpuBuffer? gatherIndices, int aRows, bool relu);

    /// <summary><c>w[g] = a_g^T · c_g</c> ([G, K, N]); an empty group's block is zero.</summary>
    bool TryGroupedRowsWeightGradFloatEnds(IGpuBuffer a, IGpuBuffer c, IGpuBuffer w, IGpuBuffer floatEnds, int groups,
        int m, int k, int n, IGpuBuffer? gatherIndices, int aRows);
}
