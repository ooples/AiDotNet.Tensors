// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Accuracy-critical activation kernels, compiled WITHOUT --use_fast_math.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    /// <summary>Nonlinear kernels whose public parity contracts require accurate libm functions.</summary>
    internal static class CudaPreciseNonlinearKernels
    {
        public static string GetSource()
        {
            return @"
#include <math.h>

extern ""C"" __global__ __launch_bounds__(256) void tanh_activation(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float v = input[idx];
    // fmaxf/fminf drop a NaN operand, so the clamp alone turned tanh(NaN) into -1.
    float x = fminf(fmaxf(v, -20.0f), 20.0f);
    output[idx] = (__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u ? v : tanhf(x);   // a bit test: fast math folds v != v
}

extern ""C"" __global__ __launch_bounds__(256) void tanh_activation_vec4(
    const float* __restrict__ input, float* __restrict__ output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 x = reinterpret_cast<const float4*>(input)[idx];
    float4 result;
    result.x = (__float_as_uint(x.x) & 0x7fffffffu) > 0x7f800000u ? x.x : tanhf(fminf(fmaxf(x.x, -20.0f), 20.0f));
    result.y = (__float_as_uint(x.y) & 0x7fffffffu) > 0x7f800000u ? x.y : tanhf(fminf(fmaxf(x.y, -20.0f), 20.0f));
    result.z = (__float_as_uint(x.z) & 0x7fffffffu) > 0x7f800000u ? x.z : tanhf(fminf(fmaxf(x.z, -20.0f), 20.0f));
    result.w = (__float_as_uint(x.w) & 0x7fffffffu) > 0x7f800000u ? x.w : tanhf(fminf(fmaxf(x.w, -20.0f), 20.0f));
    reinterpret_cast<float4*>(output)[idx] = result;
}

__device__ __forceinline__ float precise_softplus(float x)
{
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

extern ""C"" __global__ __launch_bounds__(256) void mish(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x * tanhf(precise_softplus(x));
}

extern ""C"" __global__ __launch_bounds__(256) void mish_vec4(
    const float* __restrict__ input, float* __restrict__ output, int size4)
{
    int idx0 = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    int idx1 = idx0 + blockDim.x;
    const float4* in4 = reinterpret_cast<const float4*>(input);
    float4* out4 = reinterpret_cast<float4*>(output);
    if (idx1 < size4) {
        float4 v0 = __ldg(in4 + idx0);
        float4 v1 = __ldg(in4 + idx1);
        float4 o0, o1;
        { float e = __expf(v0.x); float t = e * (e + 2.0f); o0.x = (v0.x > 20.0f) ? v0.x : (v0.x * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v0.y); float t = e * (e + 2.0f); o0.y = (v0.y > 20.0f) ? v0.y : (v0.y * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v0.z); float t = e * (e + 2.0f); o0.z = (v0.z > 20.0f) ? v0.z : (v0.z * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v0.w); float t = e * (e + 2.0f); o0.w = (v0.w > 20.0f) ? v0.w : (v0.w * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v1.x); float t = e * (e + 2.0f); o1.x = (v1.x > 20.0f) ? v1.x : (v1.x * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v1.y); float t = e * (e + 2.0f); o1.y = (v1.y > 20.0f) ? v1.y : (v1.y * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v1.z); float t = e * (e + 2.0f); o1.z = (v1.z > 20.0f) ? v1.z : (v1.z * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v1.w); float t = e * (e + 2.0f); o1.w = (v1.w > 20.0f) ? v1.w : (v1.w * __fdividef(t, t + 2.0f)); }
        out4[idx0] = o0;
        out4[idx1] = o1;
    } else if (idx0 < size4) {
        float4 v0 = __ldg(in4 + idx0);
        float4 o0;
        { float e = __expf(v0.x); float t = e * (e + 2.0f); o0.x = (v0.x > 20.0f) ? v0.x : (v0.x * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v0.y); float t = e * (e + 2.0f); o0.y = (v0.y > 20.0f) ? v0.y : (v0.y * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v0.z); float t = e * (e + 2.0f); o0.z = (v0.z > 20.0f) ? v0.z : (v0.z * __fdividef(t, t + 2.0f)); }
        { float e = __expf(v0.w); float t = e * (e + 2.0f); o0.w = (v0.w > 20.0f) ? v0.w : (v0.w * __fdividef(t, t + 2.0f)); }
        out4[idx0] = o0;
    }
}

__device__ __forceinline__ float precise_mish_deriv(float x)
{
    float tanhSoftplus = tanhf(precise_softplus(x));
    float sigmoid;
    if (x >= 0.0f) {
        float expNeg = expf(-x);
        sigmoid = 1.0f / (1.0f + expNeg);
    } else {
        float expPos = expf(x);
        sigmoid = expPos / (1.0f + expPos);
    }
    return tanhSoftplus + x * (1.0f - tanhSoftplus * tanhSoftplus) * sigmoid;
}

extern ""C"" __global__ __launch_bounds__(256) void mish_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = gradOutput[idx] * precise_mish_deriv(input[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void mish_backward_vec4(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    float* __restrict__ gradInput, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 g = reinterpret_cast<const float4*>(gradOutput)[idx];
    float4 x = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    r.x = g.x * precise_mish_deriv(x.x);
    r.y = g.y * precise_mish_deriv(x.y);
    r.z = g.z * precise_mish_deriv(x.z);
    r.w = g.w * precise_mish_deriv(x.w);
    reinterpret_cast<float4*>(gradInput)[idx] = r;
}
";
        }

        public static string[] GetKernelNames() => new[]
        {
            "tanh_activation",
            "tanh_activation_vec4",
            "mish",
            "mish_vec4",
            "mish_backward",
            "mish_backward_vec4",
        };
    }
}
