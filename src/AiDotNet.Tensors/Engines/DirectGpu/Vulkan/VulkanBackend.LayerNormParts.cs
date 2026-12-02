// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

// The statistic conversions of ILayerNormBackwardPartsBackend on Vulkan, as OpenCL has them: a training BatchNorm or
// LayerNorm whose kernel saves 1/sqrt(var + eps) reports the variance, and its backward turns that back. Composed, each
// direction was three elementwise launches (Multiply, Reciprocal, SubScalar; AddScalar, Sqrt, Reciprocal); here each is
// one, with the same operations in the same order. The input-gradient parts are not offered: their callers keep the
// composed backward.
public sealed unsafe partial class VulkanBackend : ILayerNormBackwardPartsBackend
{
    private const string NormInverseStdGlsl = @"#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer V { float variance[]; };
layout(set = 0, binding = 1) writeonly buffer S { float inverseStd[]; };
layout(push_constant) uniform P { uint n; float epsilon; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= p.n) return;
    precise float s = sqrt(variance[i] + p.epsilon);
    inverseStd[i] = 1.0 / s;
}
";

    private const string NormVarianceFromInverseStdGlsl = @"#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer V { float values[]; };
layout(push_constant) uniform P { uint n; float epsilon; } p;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= p.n) return;
    precise float s = values[i];
    precise float r = 1.0 / (s * s);
    values[i] = r - p.epsilon;
}
";

    bool ILayerNormBackwardPartsBackend.TryLayerNormInverseStd(IGpuBuffer variance, IGpuBuffer inverseStd, int rows, float epsilon)
    {
        if (rows <= 0 || variance.Size < rows || inverseStd.Size < rows || !IsGlslCompilerAvailable) return false;
        GlslUnaryOp(NormInverseStdGlsl, variance, inverseStd, rows, new[] { (uint)rows, FloatBits(epsilon) }, 2 * sizeof(uint));
        return true;
    }

    bool ILayerNormBackwardPartsBackend.TryLayerNormVarianceFromInverseStd(IGpuBuffer values, int rows, float epsilon)
    {
        if (rows <= 0 || values.Size < rows || !IsGlslCompilerAvailable) return false;
        GlslGenerateOp(NormVarianceFromInverseStdGlsl, values, rows, new[] { (uint)rows, FloatBits(epsilon) }, 2 * sizeof(uint));
        return true;
    }

    bool ILayerNormBackwardPartsBackend.TryLayerNormInputGradient(IGpuBuffer gradOutput, IGpuBuffer input,
        IGpuBuffer gamma, IGpuBuffer mean, IGpuBuffer inverseStd, IGpuBuffer gradInput, int rows, int cols) => false;

    bool ILayerNormBackwardPartsBackend.SupportsLayerNormInputGradientAdd => false;

    bool ILayerNormBackwardPartsBackend.TryLayerNormInputGradientAdd(IGpuBuffer gradOutput, IGpuBuffer input,
        IGpuBuffer gamma, IGpuBuffer mean, IGpuBuffer inverseStd, IGpuBuffer gradInput, int rows, int cols) => false;

    int ILayerNormBackwardPartsBackend.LayerNormRowBackwardScratchFloats(int rows, int cols) => 0;

    bool ILayerNormBackwardPartsBackend.TryLayerNormRowBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer mean, IGpuBuffer variance, IGpuBuffer scratch, IGpuBuffer gradInput, IGpuBuffer gradGamma,
        IGpuBuffer gradBeta, int rows, int cols, float epsilon, bool addInput, bool addGamma, bool addBeta) => false;

    int ILayerNormBackwardPartsBackend.LayerNormAffineGradientScratchFloats(int rows, int cols) => 0;

    bool ILayerNormBackwardPartsBackend.TryLayerNormAffineGradients(IGpuBuffer gradOutput, IGpuBuffer input,
        IGpuBuffer mean, IGpuBuffer inverseStd, IGpuBuffer scratch, IGpuBuffer gradGamma, IGpuBuffer gradBeta, int rows,
        int cols, bool addGamma, bool addBeta) => false;
}
