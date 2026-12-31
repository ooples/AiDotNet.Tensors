// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Reduction kernels for sum, mean, max operations.
// Works on ALL .NET versions including .NET Framework 4.6.2.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels
{
    /// <summary>
    /// GPU kernels for reduction operations (sum, max, mean, etc.).
    /// </summary>
    internal static class ReductionKernels
    {
        /// <summary>
        /// Gets all reduction kernel sources.
        /// </summary>
        public static string GetSource()
        {
            return ExactFloatKernels.OpenCl + @"
// ===========================================================================
// REDUCTION KERNELS
// ===========================================================================

#define REDUCTION_BLOCK_SIZE 256

// Parallel sum reduction
// Input is reduced to partial sums, one per workgroup
__kernel void reduce_sum(
    __global const float* input,
    __global float* output,
    __local float* scratch,
    const int size)
{
    const int globalIdx = get_global_id(0);
    const int localIdx = get_local_id(0);
    const int groupIdx = get_group_id(0);
    const int localSize = get_local_size(0);

    // Load into local memory
    scratch[localIdx] = (globalIdx < size) ? input[globalIdx] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Tree reduction in local memory
    // Ceil-halving with an explicit partner bound: localSize is NOT guaranteed to be a
        // power of two (the host clamps it to the element count), and the classic
        // stride = localSize / 2 tree silently drops the LAST element when it is odd.
        for (int stride_active = localSize, stride = (localSize + 1) / 2; stride > 0; stride_active = stride, stride = (stride > 1) ? (stride + 1) / 2 : 0) {
        if (localIdx < stride && localIdx + stride < stride_active) {
            scratch[localIdx] += scratch[localIdx + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Write partial sum
    if (localIdx == 0) {
        output[groupIdx] = scratch[0];
    }
}

// Parallel max reduction, exact on the bit patterns (ExactFloatKernels): a NaN anywhere is the result, as for NumPy, PyTorch and the CPU kernels.
// A NaN wins every merge, so it survives the tree and the later passes over the partials; ties keep the left operand.
__kernel void reduce_max(
    __global const float* input,
    __global float* output,
    __local uint* scratch,
    const int size)
{
    const int globalIdx = get_global_id(0);
    const int localIdx = get_local_id(0);
    const int groupIdx = get_group_id(0);
    const int localSize = get_local_size(0);

    // Load into local memory
    const uint loaded = (globalIdx < size) ? as_uint(input[globalIdx]) : 0xFF800000u;
    scratch[localIdx] = xf_isnan(loaded) ? 0xFFC00000u : loaded;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Tree reduction in local memory
    // Ceil-halving with an explicit partner bound: localSize is NOT guaranteed to be a
        // power of two (the host clamps it to the element count), and the classic
        // stride = localSize / 2 tree silently drops the LAST element when it is odd.
        for (int stride_active = localSize, stride = (localSize + 1) / 2; stride > 0; stride_active = stride, stride = (stride > 1) ? (stride + 1) / 2 : 0) {
        if (localIdx < stride && localIdx + stride < stride_active) {
            const uint right = scratch[localIdx + stride];
            if (xf_isnan(right) || xf_gt(right, scratch[localIdx])) scratch[localIdx] = right;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Write partial max
    if (localIdx == 0) {
        output[groupIdx] = as_float(scratch[0]);
    }
}

// Parallel min reduction, exact as reduce_max (a NaN anywhere is the result, +inf identity).
__kernel void reduce_min(
    __global const float* input,
    __global float* output,
    __local uint* scratch,
    const int size)
{
    const int globalIdx = get_global_id(0);
    const int localIdx = get_local_id(0);
    const int groupIdx = get_group_id(0);
    const int localSize = get_local_size(0);

    // Load into local memory
    const uint loaded = (globalIdx < size) ? as_uint(input[globalIdx]) : 0x7F800000u;
    scratch[localIdx] = xf_isnan(loaded) ? 0xFFC00000u : loaded;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Tree reduction in local memory
    // Ceil-halving with an explicit partner bound: localSize is NOT guaranteed to be a
        // power of two (the host clamps it to the element count), and the classic
        // stride = localSize / 2 tree silently drops the LAST element when it is odd.
        for (int stride_active = localSize, stride = (localSize + 1) / 2; stride > 0; stride_active = stride, stride = (stride > 1) ? (stride + 1) / 2 : 0) {
        if (localIdx < stride && localIdx + stride < stride_active) {
            const uint right = scratch[localIdx + stride];
            if (xf_isnan(right) || xf_lt(right, scratch[localIdx])) scratch[localIdx] = right;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Write partial min
    if (localIdx == 0) {
        output[groupIdx] = as_float(scratch[0]);
    }
}

// Sum along axis (rows or columns)
// For a 2D tensor of shape [outerSize, reduceSize], sum along the reduce dimension
__kernel void sum_axis(
    __global const float* input,
    __global float* output,
    const int outerSize,
    const int reduceSize)
{
    const int outerIdx = get_global_id(0);
    if (outerIdx >= outerSize) return;

    float sum = 0.0f;
    for (int i = 0; i < reduceSize; i++) {
        sum += input[outerIdx * reduceSize + i];
    }
    output[outerIdx] = sum;
}

// One work-group per row (#1157): strided partial sums, then a fixed local-memory tree, so long rows are read
// coalesced and summed in parallel (sum_axis gives a whole row to one work-item). Deterministic order.
// The work-group size must be a power of two no larger than 256.
__kernel void sum_axis_rows(
    __global const float* input,
    __global float* output,
    const int outerSize,
    const int reduceSize)
{
    __local float scratch[256];
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    __global const float* rowPtr = input + (size_t)row * (size_t)reduceSize;
    float sum = 0.0f;
    for (int i = lid; i < reduceSize; i += lsz) sum += rowPtr[i];
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) output[row] = scratch[0];
}

// sum_axis_rows times `scale` before the store: a row mean in the reduction's own launch instead of a sum then a
// separate Scale launch. scale is 1 / (elements averaged), which for the last pass over split partials is not
// 1 / reduceSize. CUDA and HIP name their mean kernel the same.
__kernel void reduce_mean(
    __global const float* input,
    __global float* output,
    const int outerSize,
    const int reduceSize,
    const float scale)
{
    __local float scratch[256];
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    __global const float* rowPtr = input + (size_t)row * (size_t)reduceSize;
    float sum = 0.0f;
    for (int i = lid; i < reduceSize; i += lsz) sum += rowPtr[i];
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) output[row] = scratch[0] * scale;
}

// Few long rows (#1157, the CUDA #1150 split): work-group (chunk, row) sums chunk `chunk` of row `row` into
// partial[row * chunks + chunk]; the host then reduces the partials with SumAxis. Fixed partition and order.
__kernel void sum_axis_rows_split(
    __global const float* input,
    __global float* partial,
    const int reduceSize,
    const int chunks,
    const int chunkLen)
{
    __local float scratch[256];
    const int chunk = get_group_id(0);
    const int row = get_group_id(1);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    const size_t start = (size_t)chunk * (size_t)chunkLen;
    size_t end = start + (size_t)chunkLen;
    if (end > (size_t)reduceSize) end = (size_t)reduceSize;
    __global const float* rowPtr = input + (size_t)row * (size_t)reduceSize;
    float sum = 0.0f;
    for (size_t i = start + (size_t)lid; i < end; i += (size_t)lsz) sum += rowPtr[i];
    scratch[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) partial[(size_t)row * (size_t)chunks + (size_t)chunk] = scratch[0];
}

// Max along axis
__kernel void max_axis(
    __global const float* input,
    __global float* output,
    const int outerSize,
    const int reduceSize)
{
    const int outerIdx = get_global_id(0);
    if (outerIdx >= outerSize) return;

    // The CPU ReduceMax scan, exact on the bit patterns: from -inf, take a value only when it is strictly greater, so
    // the first of equal maxima (-0 before +0) is kept. A NaN anywhere in the row is the row's result, as for NumPy
    // and PyTorch.
    __global const uint* row = (__global const uint*)input + (size_t)outerIdx * reduceSize;
    uint best = 0xFF800000u;
    for (int i = 0; i < reduceSize; i++) {
        if (xf_isnan(row[i])) { best = row[i]; break; }
        if (xf_gt(row[i], best)) best = row[i];
    }
    output[outerIdx] = as_float(best);
}


// ============================================================================
// Extended reductions: mean, variance, std, product, norm, logsumexp, cumsum
// ============================================================================


__kernel void variance_axis(
    __global const float* input, __global float* output,
    int outerSize, int reduceSize)
{
    int idx = get_global_id(0);
    if (idx >= outerSize) return;
    int base_idx = idx * reduceSize;
    float sum = 0.0f;
    for (int j = 0; j < reduceSize; j++) sum += input[base_idx + j];
    float mean = sum / (float)reduceSize;
    float var_sum = 0.0f;
    for (int j = 0; j < reduceSize; j++) { float d = input[base_idx + j] - mean; var_sum += d * d; }
    output[idx] = var_sum / (float)reduceSize;
}

__kernel void std_axis(
    __global const float* input, __global float* output,
    int outerSize, int reduceSize)
{
    int idx = get_global_id(0);
    if (idx >= outerSize) return;
    int base_idx = idx * reduceSize;
    float sum = 0.0f;
    for (int j = 0; j < reduceSize; j++) sum += input[base_idx + j];
    float mean = sum / (float)reduceSize;
    float var_sum = 0.0f;
    for (int j = 0; j < reduceSize; j++) { float d = input[base_idx + j] - mean; var_sum += d * d; }
    output[idx] = sqrt(var_sum / (float)reduceSize);
}

// Single-pass coalesced workgroup-per-row parallel Welford variance/std reductions
__kernel void variance_axis_rows(
    __global const float* input, __global float* output,
    int outerSize, int reduceSize)
{
    int row = get_group_id(0);
    int tid = get_local_id(0);
    if (row >= outerSize) return;
    int base_idx = row * reduceSize;

    float mean = 0.0f;
    float m2 = 0.0f;
    float count = 0.0f;
    for (int j = tid; j < reduceSize; j += 256) {
        float x = input[base_idx + j];
        count += 1.0f;
        float delta = x - mean;
        mean += delta / count;
        m2 += delta * (x - mean);
    }

    __local float s_mean[256];
    __local float s_m2[256];
    __local float s_cnt[256];
    s_mean[tid] = mean;
    s_m2[tid] = m2;
    s_cnt[tid] = count;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float cA = s_cnt[tid];
            float cB = s_cnt[tid + s];
            if (cB > 0.0f) {
                if (cA == 0.0f) {
                    s_mean[tid] = s_mean[tid + s];
                    s_m2[tid] = s_m2[tid + s];
                    s_cnt[tid] = cB;
                } else {
                    float cAB = cA + cB;
                    float delta = s_mean[tid + s] - s_mean[tid];
                    s_mean[tid] = s_mean[tid] + delta * (cB / cAB);
                    s_m2[tid] = s_m2[tid] + s_m2[tid + s] + delta * delta * (cA * cB / cAB);
                    s_cnt[tid] = cAB;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) output[row] = s_m2[0] / (float)reduceSize;
}

__kernel void std_axis_rows(
    __global const float* input, __global float* output,
    int outerSize, int reduceSize)
{
    int row = get_group_id(0);
    int tid = get_local_id(0);
    if (row >= outerSize) return;
    int base_idx = row * reduceSize;

    float mean = 0.0f;
    float m2 = 0.0f;
    float count = 0.0f;
    for (int j = tid; j < reduceSize; j += 256) {
        float x = input[base_idx + j];
        count += 1.0f;
        float delta = x - mean;
        mean += delta / count;
        m2 += delta * (x - mean);
    }

    __local float s_mean[256];
    __local float s_m2[256];
    __local float s_cnt[256];
    s_mean[tid] = mean;
    s_m2[tid] = m2;
    s_cnt[tid] = count;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float cA = s_cnt[tid];
            float cB = s_cnt[tid + s];
            if (cB > 0.0f) {
                if (cA == 0.0f) {
                    s_mean[tid] = s_mean[tid + s];
                    s_m2[tid] = s_m2[tid + s];
                    s_cnt[tid] = cB;
                } else {
                    float cAB = cA + cB;
                    float delta = s_mean[tid + s] - s_mean[tid];
                    s_mean[tid] = s_mean[tid] + delta * (cB / cAB);
                    s_m2[tid] = s_m2[tid] + s_m2[tid + s] + delta * delta * (cA * cB / cAB);
                    s_cnt[tid] = cAB;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) output[row] = sqrt(s_m2[0] / (float)reduceSize);
}

__kernel void product_axis(
    __global const float* input, __global float* output,
    int outerSize, int reduceSize)
{
    int idx = get_global_id(0);
    if (idx >= outerSize) return;
    float prod = 1.0f;
    int base_idx = idx * reduceSize;
    for (int j = 0; j < reduceSize; j++) prod *= input[base_idx + j];
    output[idx] = prod;
}

__kernel void norm_axis(
    __global const float* input, __global float* output,
    int outerSize, int reduceSize)
{
    int idx = get_global_id(0);
    if (idx >= outerSize) return;
    float sum_sq = 0.0f;
    int base_idx = idx * reduceSize;
    for (int j = 0; j < reduceSize; j++) { float v = input[base_idx + j]; sum_sq += v * v; }
    output[idx] = sqrt(sum_sq);
}

__kernel void logsumexp_axis(
    __global const float* input, __global float* output,
    int outerSize, int reduceSize)
{
    int idx = get_global_id(0);
    if (idx >= outerSize) return;
    int base_idx = idx * reduceSize;
    float max_val = -INFINITY;
    for (int j = 0; j < reduceSize; j++) max_val = fmax(max_val, input[base_idx + j]);
    float sum_exp = 0.0f;
    for (int j = 0; j < reduceSize; j++) sum_exp += exp(input[base_idx + j] - max_val);
    output[idx] = max_val + log(sum_exp);
}

__kernel void cumsum_axis(
    __global const float* input, __global float* output,
    int outerSize, int innerSize)
{
    int idx = get_global_id(0);
    if (idx >= outerSize) return;
    int base_idx = idx * innerSize;
    float running = 0.0f;
    for (int j = 0; j < innerSize; j++) { running += input[base_idx + j]; output[base_idx + j] = running; }
}

__kernel void scalar_minus_tensor(
    __global const float* input, __global float* output,
    float scalar, int size)
{
    int idx = get_global_id(0);
    if (idx >= size) return;
    output[idx] = scalar - input[idx];
}

__kernel void normalize_l2(
    __global const float* input, __global float* output,
    int outerSize, int innerSize)
{
    int row = get_global_id(0);
    if (row >= outerSize) return;
    int base_idx = row * innerSize;
    float sum_sq = 0.0f;
    for (int j = 0; j < innerSize; j++) { float v = input[base_idx + j]; sum_sq += v * v; }
    float inv_norm = 1.0f / (sqrt(sum_sq) + 1e-12f);
    for (int j = 0; j < innerSize; j++) output[base_idx + j] = input[base_idx + j] * inv_norm;
}

__kernel void reduce_sum_backward(
    __global const float* grad_output, __global float* grad_input,
    int outerSize, int reduceSize)
{
    int idx = get_global_id(0);
    if (idx >= outerSize * reduceSize) return;
    grad_input[idx] = grad_output[idx / reduceSize];
}

__kernel void reduce_mean_backward(
    __global const float* grad_output, __global float* grad_input,
    int outerSize, int reduceSize)
{
    int idx = get_global_id(0);
    if (idx >= outerSize * reduceSize) return;
    grad_input[idx] = grad_output[idx / reduceSize] / (float)reduceSize;
}

__kernel void reduce_sum_of_squares(
    __global const float* input, __global float* output,
    int outerSize, int reduceSize)
{
    int idx = get_global_id(0);
    if (idx >= outerSize) return;
    int base_idx = idx * reduceSize;
    float sum_sq = 0.0f;
    for (int j = 0; j < reduceSize; j++) { float v = input[base_idx + j]; sum_sq += v * v; }
    output[idx] = sum_sq;
}
";
        }

        /// <summary>
        /// Gets kernel names for compilation.
        /// </summary>
        public static string[] GetKernelNames()
        {
            return new string[]
            {
                "reduce_sum", "reduce_max", "reduce_min",
                "sum_axis", "sum_axis_rows", "reduce_mean", "sum_axis_rows_split", "max_axis", "variance_axis", "std_axis", "variance_axis_rows", "std_axis_rows",
                "product_axis", "norm_axis", "logsumexp_axis",
                "cumsum_axis", "scalar_minus_tensor", "normalize_l2",
                "reduce_sum_backward", "reduce_mean_backward",
                "reduce_sum_of_squares"
            };
        }
    }
}
