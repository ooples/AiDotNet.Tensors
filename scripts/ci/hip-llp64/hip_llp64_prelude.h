// Minimal HIP device prelude for the offline gate's Windows-host (LLP64) pass.
//
// On a Windows host HIP compiles device code with the host's data model (-aux-triple x86_64-pc-windows-msvc), so
// `long` is 32 bits on the device too. Linux HIP headers static_assert LP64 and cannot be used for that pass, so this
// prelude supplies just the subset of the runtime the self-contained matrix-core modules use. It is compiled with
// -nogpuinc; anything missing here fails the pass loudly instead of being silently skipped. The
// gate compiles each module twice with this prelude, once per host data model, and requires identical device assembly:
// any dependence on sizeof(long) (32-bit `long` packing, index overflow) changes codegen and fails the gate.
#pragma once

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(n, ...) __attribute__((amdgpu_flat_work_group_size(1, n)))

#ifndef AIDN_EXPECT_SIZEOF_LONG
#error "define AIDN_EXPECT_SIZEOF_LONG (4 for the Windows aux-triple pass, 8 for the Linux reference pass)"
#endif
static_assert(sizeof(long) == AIDN_EXPECT_SIZEOF_LONG, "aux-triple data model does not match the pass");
static_assert(sizeof(long long) == 8, "long long must be 64-bit");

struct aidn_llp64_dim3 { unsigned int x, y, z; };
__device__ __forceinline__ aidn_llp64_dim3 aidn_llp64_tid()
{
    return { __builtin_amdgcn_workitem_id_x(), __builtin_amdgcn_workitem_id_y(), __builtin_amdgcn_workitem_id_z() };
}
__device__ __forceinline__ aidn_llp64_dim3 aidn_llp64_bid()
{
    return { __builtin_amdgcn_workgroup_id_x(), __builtin_amdgcn_workgroup_id_y(), __builtin_amdgcn_workgroup_id_z() };
}
__device__ __forceinline__ aidn_llp64_dim3 aidn_llp64_bdim()
{
    return { __builtin_amdgcn_workgroup_size_x(), __builtin_amdgcn_workgroup_size_y(), __builtin_amdgcn_workgroup_size_z() };
}
__device__ __forceinline__ aidn_llp64_dim3 aidn_llp64_gdim()
{
    return { __builtin_amdgcn_grid_size_x() / __builtin_amdgcn_workgroup_size_x(),
             __builtin_amdgcn_grid_size_y() / __builtin_amdgcn_workgroup_size_y(),
             __builtin_amdgcn_grid_size_z() / __builtin_amdgcn_workgroup_size_z() };
}
#define threadIdx (aidn_llp64_tid())
#define blockIdx (aidn_llp64_bid())
#define blockDim (aidn_llp64_bdim())
#define gridDim (aidn_llp64_gdim())

__device__ __forceinline__ void __syncthreads()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

__device__ __forceinline__ int __shfl_down(int v, unsigned int delta, int width = __AMDGCN_WAVEFRONT_SIZE)
{
    int lane = (int)__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
    int src = (lane & (width - 1)) + (int)delta < width ? lane + (int)delta : lane;
    return __builtin_amdgcn_ds_bpermute(src << 2, v);
}
__device__ __forceinline__ float __shfl_down(float v, unsigned int delta, int width = __AMDGCN_WAVEFRONT_SIZE)
{
    return __builtin_bit_cast(float, __shfl_down(__builtin_bit_cast(int, v), delta, width));
}

__device__ __forceinline__ float expf(float x) { return __builtin_expf(x); }
// No device libcall exists for tanh without the device libraries (-nogpulib); codegen only needs a body.
__device__ __forceinline__ float tanhf(float x) { return 1.0f - 2.0f / (__builtin_expf(2.0f * x) + 1.0f); }
__device__ __forceinline__ float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ __forceinline__ float fminf(float a, float b) { return __builtin_fminf(a, b); }
__device__ __forceinline__ float fabsf(float a) { return __builtin_fabsf(a); }
__device__ __forceinline__ float sqrtf(float a) { return __builtin_sqrtf(a); }
__device__ __forceinline__ float logf(float a) { return __builtin_logf(a); }
__device__ __forceinline__ float ldexpf(float a, int e) { return __builtin_ldexpf(a, e); }
