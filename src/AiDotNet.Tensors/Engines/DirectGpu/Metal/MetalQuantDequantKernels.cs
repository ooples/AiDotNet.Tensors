// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Metal Shading Language (MSL) kernels for INT4 group dequantization, OCP FP8 E4M3FN
// 2D block-scaled dequantization (including subnormals), and causal depthwise Conv1D + SiLU.
// Kept in a dedicated internal class (never modifying frozen MetalKernels.ElementWiseKernels).

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

internal static class MetalQuantDequantKernels
{
    internal const int GroupSize = 256;
    internal const string DequantInt4KernelName = "dequant_int4_to_fp32";
    internal const string DequantFp8E4M3Scaled2DKernelName = "dequant_fp8_e4m3_scaled2d_to_fp32";
    internal const string CausalDepthwiseConv1dSiluKernelName = "causal_depthwise_conv1d_silu";

    internal static string[] GetKernelNames() => new[]
    {
        DequantInt4KernelName,
        DequantFp8E4M3Scaled2DKernelName,
        CausalDepthwiseConv1dSiluKernelName
    };

    internal static string GetSource() => @"
#include <metal_stdlib>
using namespace metal;

kernel void dequant_int4_to_fp32(
    device const uchar* weightsInt4Packed [[buffer(0)]],
    device const float* scalesFp32 [[buffer(1)]],
    device float* outFp32 [[buffer(2)]],
    constant int& numElements [[buffer(3)]],
    constant int& groupSize [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint stride [[threads_per_grid]])
{
    long total = (long)numElements;
    for (long idx = (long)gid; idx < total; idx += (long)stride)
    {
        uchar packed = weightsInt4Packed[idx >> 1];
        int nib = (idx & 1L) ? ((packed >> 4) & 0xF) : (packed & 0xF);
        int q = (nib & 0x7) - (nib & 0x8);
        outFp32[idx] = (float)q * scalesFp32[idx / groupSize];
    }
}

inline float decode_ocp_fp8_e4m3_exact(uchar raw)
{
    uint r = (uint)raw;
    uint mag = r & 0x7Fu;
    uint sign = (r >> 7) & 1u;
    if (mag == 0x7Fu) return as_type<float>(0x7FC00000u);
    if (mag == 0u) return as_type<float>(sign << 31);

    uint exp4 = (r >> 3) & 0xFu;
    uint m3 = r & 0x7u;
    if (exp4 == 0u)
    {
        float val = (float)m3 * 0.001953125f;
        return sign != 0u ? -val : val;
    }

    int exp32 = (int)exp4 - 7 + 127;
    uint bits = (sign << 31) | ((uint)exp32 << 23) | (m3 << 20);
    return as_type<float>(bits);
}

kernel void dequant_fp8_e4m3_scaled2d_to_fp32(
    device const uchar* weightsFp8 [[buffer(0)]],
    device const float* scales2DFp32 [[buffer(1)]],
    device float* outFp32 [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& cols [[buffer(4)]],
    constant int& blockRows [[buffer(5)]],
    constant int& blockCols [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint stride [[threads_per_grid]])
{
    long total = (long)rows * (long)cols;
    int scaleCols = 1 + (cols - 1) / blockCols;
    for (long idx = (long)gid; idx < total; idx += (long)stride)
    {
        int r = (int)(idx / cols);
        int c = (int)(idx - (long)r * cols);
        int sr = r / blockRows;
        int sc = c / blockCols;
        outFp32[idx] = decode_ocp_fp8_e4m3_exact(weightsFp8[idx]) * scales2DFp32[(long)sr * scaleCols + sc];
    }
}

kernel void causal_depthwise_conv1d_silu(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& batch [[buffer(3)]],
    constant int& seqLen [[buffer(4)]],
    constant int& channels [[buffer(5)]],
    constant int& kernelSize [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint stride [[threads_per_grid]])
{
    long total = (long)batch * (long)seqLen * (long)channels;
    for (long idx = (long)gid; idx < total; idx += (long)stride)
    {
        int c = (int)(idx % channels);
        long bt = idx / channels;
        int t = (int)(bt % seqLen);
        long bBase = (bt / seqLen) * (long)seqLen;
        long wBase = (long)c * (long)kernelSize;
        float acc = 0.0f;
        for (int k = 0; k < kernelSize; ++k)
        {
            int srcT = t - (kernelSize - 1 - k);
            if (srcT >= 0)
                acc += input[(bBase + srcT) * (long)channels + c] * weight[wBase + k];
        }
        output[idx] = (acc >= 0.0f)
            ? (acc / (1.0f + exp(-acc)))
            : (acc * exp(acc) / (1.0f + exp(acc)));
    }
}
";
}
