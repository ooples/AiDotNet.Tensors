// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Standard open-primitive CUDA kernels for INT4 group dequantization, OCP FP8 E4M3
// block-scaled dequantization (including subnormals), and causal depthwise Conv1D + SiLU.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

internal static class CudaQuantDequantKernels
{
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
// Symmetric signed INT4 group dequantization to FP32.
// Layout: 2 signed two's-complement nibbles per byte (low nibble = even index, high nibble = odd index),
// symmetric range [-7..+7] (two's-complement decode covers [-8..+7]), flattened group-wise FP32 scales.
extern ""C"" __global__ void dequant_int4_to_fp32(
    const unsigned char* __restrict__ weightsInt4Packed,
    const float* __restrict__ scalesFp32,
    float* __restrict__ outFp32,
    int numElements,
    int groupSize)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)numElements) return;

    unsigned char packed = weightsInt4Packed[idx >> 1];
    int nib = (idx & 1LL) ? ((packed >> 4) & 0xF) : (packed & 0xF);
    int q = (nib & 0x7) - (nib & 0x8);
    float scale = scalesFp32[idx / groupSize];
    outFp32[idx] = (float)q * scale;
}

// Exact OCP FP8 E4M3FN decode (S=1, E=4, M=3, bias=7, no infinities, 0x7F/0xFF = NaN).
// Subnormals (exp4 == 0, m3 != 0): (-1)^sign * m3 * 2^-9 = (-1)^sign * m3 * 0.001953125f.
__device__ __forceinline__ float decode_ocp_fp8_e4m3_exact(unsigned char raw)
{
    unsigned int r = (unsigned int)raw;
    unsigned int mag = r & 0x7Fu;
    unsigned int sign = (r >> 7) & 1u;
    if (mag == 0x7Fu) return __uint_as_float(0x7FC00000u);
    if (mag == 0u) return __uint_as_float(sign << 31);

    unsigned int exp4 = (r >> 3) & 0xFu;
    unsigned int m3 = r & 0x7u;
    if (exp4 == 0u)
    {
        float val = (float)m3 * 0.001953125f;
        return sign ? -val : val;
    }

    int exp32 = (int)exp4 - 7 + 127;
    unsigned int bits = (sign << 31) | ((unsigned int)exp32 << 23) | (m3 << 20);
    return __uint_as_float(bits);
}

// OCP FP8 E4M3FN 2D block-scaled dequantization to FP32.
// weightsFp8, outFp32: [rows, cols] row-major.
// scales2DFp32: [ceil(rows / blockRows), ceil(cols / blockCols)] row-major (e.g. 128x128 blocks).
extern ""C"" __global__ void dequant_fp8_e4m3_scaled2d_to_fp32(
    const unsigned char* __restrict__ weightsFp8,
    const float* __restrict__ scales2DFp32,
    float* __restrict__ outFp32,
    int rows,
    int cols,
    int blockRows,
    int blockCols)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)rows * (long long)cols;
    if (idx >= total) return;

    int r = (int)(idx / cols);
    int c = (int)(idx - (long long)r * cols);
    int scaleCols = 1 + (cols - 1) / blockCols;
    int sr = r / blockRows;
    int sc = c / blockCols;
    float s = scales2DFp32[(long long)sr * scaleCols + sc];
    outFp32[idx] = decode_ocp_fp8_e4m3_exact(weightsFp8[idx]) * s;
}

// Zero-padded left causal depthwise 1D convolution fused with SiLU activation: y = silu(x * w).
// input, output: [batch, seqLen, channels] contiguous row-major (channels-last).
// weight: [channels, kernelSize] row-major (k = 0 is oldest tap t - (kernelSize - 1), k = kernelSize - 1 is tap t).
extern ""C"" __global__ void causal_depthwise_conv1d_silu(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch,
    int seqLen,
    int channels,
    int kernelSize)
{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)batch * (long long)seqLen * (long long)channels;
    if (idx >= total) return;

    int c = (int)(idx % channels);
    long long bt = idx / channels;
    int t = (int)(bt % seqLen);
    long long bBase = (bt / seqLen) * (long long)seqLen;
    long long wBase = (long long)c * (long long)kernelSize;

    float acc = 0.0f;
    for (int k = 0; k < kernelSize; ++k)
    {
        int srcT = t - (kernelSize - 1 - k);
        if (srcT >= 0)
        {
            acc += input[(bBase + srcT) * (long long)channels + c] * weight[wBase + k];
        }
    }
    output[idx] = (acc >= 0.0f)
        ? (acc / (1.0f + expf(-acc)))
        : (acc * expf(acc) / (1.0f + expf(acc)));
}
";
}
