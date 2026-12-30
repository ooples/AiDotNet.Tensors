namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

/// <summary>
/// HIP SoftmaxVariant kernels — shared source with CUDA (HIP is CUDA-compatible).
/// </summary>
public static class HipSoftmaxVariantKernels
{
    public static string GetSource() => AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaSoftmaxVariantKernels.GetSource() + @"

__device__ __forceinline__ void hip_online_softmax_update(float& m, float& s, float x)
{
    if (x > m) {
        s = (m == -INFINITY) ? 1.0f : (s * expf(m - x) + 1.0f);
        m = x;
    } else if (x != -INFINITY) {
        s += expf(x - m);
    }
}

__device__ __forceinline__ void hip_online_softmax_combine(float& m, float& s, float m2, float s2)
{
    if (m2 == -INFINITY) return;
    if (m == -INFINITY) { m = m2; s = s2; return; }
    if (m2 > m) {
        s = s * expf(m - m2) + s2;
        m = m2;
    } else {
        s = s + s2 * expf(m2 - m);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void log_softmax_block(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int row = blockIdx.x;
    if (row >= outerSize) return;
    int tid = threadIdx.x;
    const float* in_row = input + (size_t)row * innerSize;
    float* out_row = output + (size_t)row * innerSize;
    bool vec4 = ((innerSize & 3) == 0) && ((((size_t)in_row | (size_t)out_row) & 15u) == 0u);
    float m = -INFINITY;
    float s = 0.0f;
    if (vec4) {
        int n4 = innerSize >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in_row);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = in4[i];
            hip_online_softmax_update(m, s, v.x);
            hip_online_softmax_update(m, s, v.y);
            hip_online_softmax_update(m, s, v.z);
            hip_online_softmax_update(m, s, v.w);
        }
    } else {
        for (int i = tid; i < innerSize; i += blockDim.x) {
            hip_online_softmax_update(m, s, in_row[i]);
        }
    }
    __shared__ float sm_m[256];
    __shared__ float sm_s[256];
    sm_m[tid] = m;
    sm_s[tid] = s;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            hip_online_softmax_combine(sm_m[tid], sm_s[tid], sm_m[tid + stride], sm_s[tid + stride]);
        }
        __syncthreads();
    }
    float lse = sm_m[0] + logf(sm_s[0]);
    if (vec4) {
        int n4 = innerSize >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in_row);
        float4* out4 = reinterpret_cast<float4*>(out_row);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = in4[i];
            out4[i] = make_float4(v.x - lse, v.y - lse, v.z - lse, v.w - lse);
        }
    } else {
        for (int i = tid; i < innerSize; i += blockDim.x) {
            out_row[i] = in_row[i] - lse;
        }
    }
}
";

    public static string[] GetKernelNames()
    {
        var baseNames = AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaSoftmaxVariantKernels.GetKernelNames();
        var result = new string[baseNames.Length + 1];
        System.Array.Copy(baseNames, result, baseNames.Length);
        result[baseNames.Length] = "log_softmax_block";
        return result;
    }
}
