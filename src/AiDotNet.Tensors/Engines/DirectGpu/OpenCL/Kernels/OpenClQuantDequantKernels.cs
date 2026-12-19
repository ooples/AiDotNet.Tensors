// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Standard open-primitive OpenCL C kernels for INT4 group dequantization, OCP FP8 E4M3FN
// block-scaled dequantization (including subnormals), and causal depthwise Conv1D + SiLU.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

internal static class OpenClQuantDequantKernels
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
__kernel void dequant_int4_to_fp32(
    __global const uchar* weightsInt4Packed,
    __global const float* scalesFp32,
    __global float* outFp32,
    int numElements,
    int groupSize)
{
    long gid = (long)get_global_id(0);
    long stride = (long)get_global_size(0);
    long total = (long)numElements;
    for (long idx = gid; idx < total; idx += stride)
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
    if (mag == 0x7Fu) return as_float(0x7FC00000u);
    if (mag == 0u) return as_float(sign << 31);

    uint exp4 = (r >> 3) & 0xFu;
    uint m3 = r & 0x7u;
    if (exp4 == 0u)
    {
        float val = (float)m3 * 0.001953125f;
        return sign ? -val : val;
    }

    int exp32 = (int)exp4 - 7 + 127;
    uint bits = (sign << 31) | ((uint)exp32 << 23) | (m3 << 20);
    return as_float(bits);
}

__kernel void dequant_fp8_e4m3_scaled2d_to_fp32(
    __global const uchar* weightsFp8,
    __global const float* scales2DFp32,
    __global float* outFp32,
    int rows,
    int cols,
    int blockRows,
    int blockCols)
{
    long gid = (long)get_global_id(0);
    long stride = (long)get_global_size(0);
    long total = (long)rows * (long)cols;
    int scaleCols = 1 + (cols - 1) / blockCols;
    for (long idx = gid; idx < total; idx += stride)
    {
        int r = (int)(idx / cols);
        int c = (int)(idx - (long)r * cols);
        int sr = r / blockRows;
        int sc = c / blockCols;
        outFp32[idx] = decode_ocp_fp8_e4m3_exact(weightsFp8[idx]) * scales2DFp32[(long)sr * scaleCols + sc];
    }
}

__kernel void causal_depthwise_conv1d_silu(
    __global const float* input,
    __global const float* weight,
    __global float* output,
    int batch,
    int seqLen,
    int channels,
    int kernelSize)
{
    long gid = (long)get_global_id(0);
    long stride = (long)get_global_size(0);
    long total = (long)batch * (long)seqLen * (long)channels;
    for (long idx = gid; idx < total; idx += stride)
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
