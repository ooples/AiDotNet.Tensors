// Copyright (c) CrowdTrainer LLC. All rights reserved.
// GLSL 450 compute shaders for INT4 group dequantization, OCP FP8 E4M3FN
// 2D block-scaled dequantization (including subnormals), and causal depthwise Conv1D + SiLU.
// Uses portable 32-bit word loads (no 8-bit storage extension required).

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

internal static class VulkanQuantDequantKernels
{
    public const int GroupSize = 256;

    internal static readonly string DequantInt4ToFp32 = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { uint w_packed[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float scales[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float out_buf[]; };
layout(push_constant) uniform Params { int numElements; int groupSize; } pm;

void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    uint total = uint(pm.numElements);
    uint gs = uint(pm.groupSize);
    for (uint idx = gid; idx < total; idx += stride) {
        uint byteIdx = idx >> 1u;
        uint word = w_packed[byteIdx >> 2u];
        uint packed = (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
        uint nib = ((idx & 1u) != 0u) ? ((packed >> 4u) & 0xFu) : (packed & 0xFu);
        int q = int(nib & 7u) - int(nib & 8u);
        out_buf[idx] = float(q) * scales[idx / gs];
    }
}
";

    internal static readonly string DequantFp8E4M3Scaled2DToFp32 = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { uint w_fp8[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float scales[]; };
layout(std430, set = 0, binding = 2) buffer B2 { uint out_buf[]; };
layout(push_constant) uniform Params { int rows; int cols; int blockRows; int blockCols; } pm;

float decode_ocp_fp8_e4m3_exact(uint r) {
    uint mag = r & 0x7Fu;
    uint sign = (r >> 7u) & 1u;
    if (mag == 0x7Fu) return uintBitsToFloat(0x7FC00000u);
    if (mag == 0u) return uintBitsToFloat(sign << 31u);
    uint exp4 = (r >> 3u) & 0xFu;
    uint m3 = r & 0x7u;
    if (exp4 == 0u) {
        float val = float(m3) * 0.001953125f;
        return (sign != 0u) ? -val : val;
    }
    uint exp32 = exp4 - 7u + 127u;
    uint bits = (sign << 31u) | ((exp32 & 0xFFu) << 23u) | (m3 << 20u);
    return uintBitsToFloat(bits);
}

void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    uint rows = uint(pm.rows);
    uint cols = uint(pm.cols);
    uint br = uint(pm.blockRows);
    uint bc = uint(pm.blockCols);
    uint total = rows * cols;
    uint scaleCols = 1u + (cols - 1u) / bc;
    for (uint idx = gid; idx < total; idx += stride) {
        uint r = idx / cols;
        uint c = idx - r * cols;
        uint word = w_fp8[idx >> 2u];
        uint raw = (word >> ((idx & 3u) << 3u)) & 0xFFu;
        uint sr = r / br;
        uint sc = c / bc;
        // NaN is written as bits: without shaderSignedZeroInfNanPreserveFloat32 a driver may assume no NaN reaches a
        // multiply, and one folded NaN * scale to 0.
        out_buf[idx] = (raw & 0x7Fu) == 0x7Fu
            ? 0x7FC00000u
            : floatBitsToUint(decode_ocp_fp8_e4m3_exact(raw) * scales[sr * scaleCols + sc]);
    }
}
";

    internal static readonly string CausalDepthwiseConv1dSilu = @"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float in_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { float w_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float out_buf[]; };
layout(push_constant) uniform Params { int batch; int seqLen; int channels; int kernelSize; } pm;

void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    uint batch = uint(pm.batch);
    uint seqLen = uint(pm.seqLen);
    uint channels = uint(pm.channels);
    int kernelSize = pm.kernelSize;
    uint total = batch * seqLen * channels;
    for (uint idx = gid; idx < total; idx += stride) {
        uint c = idx % channels;
        uint bt = idx / channels;
        int t = int(bt % seqLen);
        uint bBase = (bt / seqLen) * seqLen;
        uint wBase = c * uint(kernelSize);
        float acc = 0.0f;
        for (int k = 0; k < kernelSize; ++k) {
            int srcT = t - (kernelSize - 1 - k);
            if (srcT >= 0) {
                acc += in_buf[(bBase + uint(srcT)) * channels + c] * w_buf[wBase + uint(k)];
            }
        }
        out_buf[idx] = (acc >= 0.0f)
            ? (acc / (1.0f + exp(-acc)))
            : (acc * exp(acc) / (1.0f + exp(acc)));
    }
}
";

    internal static (string Shader, int Bindings, int PushInts)[] GetAllSpecs() => new[]
    {
        (DequantInt4ToFp32, 3, 2),
        (DequantFp8E4M3Scaled2DToFp32, 3, 4),
        (CausalDepthwiseConv1dSilu, 3, 4)
    };
}
