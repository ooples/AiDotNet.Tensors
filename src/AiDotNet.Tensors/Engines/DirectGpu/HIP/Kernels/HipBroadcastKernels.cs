namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

/// <summary>
/// HIP Broadcast kernels — shared source with CUDA (HIP is CUDA-compatible).
/// </summary>
public static class HipBroadcastKernels
{
    public static string GetSource() => AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaBroadcastKernels.GetSource() + @"

extern ""C"" __global__ __launch_bounds__(256) void broadcast_add_last_vec4(
    const float4* __restrict__ a, const float4* __restrict__ b,
    float4* __restrict__ output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize * innerSize4) return;
    float4 va = a[idx]; float4 vb = b[idx % innerSize4];
    output[idx] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
}
extern ""C"" __global__ __launch_bounds__(256) void broadcast_sub_last_vec4(
    const float4* __restrict__ a, const float4* __restrict__ b,
    float4* __restrict__ output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize * innerSize4) return;
    float4 va = a[idx]; float4 vb = b[idx % innerSize4];
    output[idx] = make_float4(va.x - vb.x, va.y - vb.y, va.z - vb.z, va.w - vb.w);
}
extern ""C"" __global__ __launch_bounds__(256) void broadcast_mul_last_vec4(
    const float4* a, const float4* __restrict__ b,
    float4* output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize * innerSize4) return;
    float4 va = a[idx]; float4 vb = b[idx % innerSize4];
    output[idx] = make_float4(va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w);
}
extern ""C"" __global__ __launch_bounds__(256) void broadcast_div_last_vec4(
    const float4* __restrict__ a, const float4* __restrict__ b,
    float4* __restrict__ output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize * innerSize4) return;
    float4 va = a[idx]; float4 vb = b[idx % innerSize4];
    output[idx] = make_float4(va.x / (vb.x + 1e-12f), va.y / (vb.y + 1e-12f), va.z / (vb.z + 1e-12f), va.w / (vb.w + 1e-12f));
}
";

    public static string[] GetKernelNames()
    {
        var baseNames = AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaBroadcastKernels.GetKernelNames();
        var extra = new[] { "broadcast_add_last_vec4", "broadcast_sub_last_vec4", "broadcast_mul_last_vec4", "broadcast_div_last_vec4" };
        var result = new string[baseNames.Length + extra.Length];
        System.Array.Copy(baseNames, result, baseNames.Length);
        System.Array.Copy(extra, 0, result, baseNames.Length, extra.Length);
        return result;
    }
}
