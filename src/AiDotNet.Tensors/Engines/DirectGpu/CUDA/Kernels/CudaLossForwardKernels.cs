namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

/// <summary>
/// Fused CUDA kernels for loss function forward passes: CrossEntropy, MSE, BCE.
/// Each kernel computes per-sample loss in a single pass.
/// </summary>
public static class CudaLossForwardKernels
{
    public static string GetSource()
    {
        return @"
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

// ============================================================================
// Cross-Entropy Loss: -sum(target * log(pred)) per sample
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_loss(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ loss,
    int batchSize, int numClasses)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batchSize) return;

    // TensorCrossEntropyLoss takes LOGITS, not probabilities. This kernel did
    //     sample_loss -= target * logf(fmaxf(pred, 1e-7f));
    // i.e. -sum(t * log(pred)) treating pred as a probability, which diverges from CpuEngine's softmax
    // cross-entropy. Compute the numerically-stable softmax CE from logits instead: logSumExp, then
    // -sum_c t[c] * (logit[c] - logSumExp).
    //
    // FOUND BY AUDIT, NOT BY A FAILING TEST -- and LATENT, not live. DirectGpuTensorEngine's
    // TensorCrossEntropyLoss composes softmax-CE out of resident primitives (MaxAxis/OuterProduct/Exp/
    // SumAxis/Log/Clamp/Multiply) so it works on backends without IGpuBatchExecution, and therefore never
    // dispatches this kernel. Nothing in the engine calls the 5-arg IDirectGpuBackend.CrossEntropyLoss
    // overload today, so no test covers this path and the op-parity counts are unchanged by this fix.
    // It is corrected anyway because the overload is public backend API: any external caller got a value
    // that silently disagreed with CpuEngine. If the engine is ever routed to this kernel, the composed
    // path above is the reference to match.
    float maxVal = -INFINITY;
    for (int c = 0; c < numClasses; c++)
        maxVal = fmaxf(maxVal, predictions[b * numClasses + c]);

    float sumExp = 0.0f;
    for (int c = 0; c < numClasses; c++)
        sumExp += expf(predictions[b * numClasses + c] - maxVal);
    // -sum(t * (logit - max)) + log(sumExp) * sum(t): maxVal + logf(sumExp) rounds the normalizer away for large
    // logits, and fast math may fold (logit - max) - log(sumExp) back into logit - (max + log(sumExp)); summing t * (logit - max) and t apart keeps the normalizer.
    float shifted = 0.0f, targetSum = 0.0f;
    for (int c = 0; c < numClasses; c++) {
        float t = targets[b * numClasses + c];
        shifted += t * (predictions[b * numClasses + c] - maxVal);
        targetSum += t;
    }
    loss[b] = logf(sumExp) * targetSum - shifted;
}

// High-throughput 1-block-per-row online softmax cross-entropy loss with warp-shuffle reduction.
// Single pass over predictions and targets, 100% coalesced across 256 threads per row.
// Parity tracking (per CudaConvWinogradKernels pattern): CUDA-only fast path for now; peer backend
// follow-up parity tracked under #2023 for HIP, Metal, OpenCL, Vulkan, and WebGPU (which continue to
// serve their existing cross_entropy_loss / bx_row_loss routes until each backend port lands).
extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_loss_block(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ loss,
    int batchSize, int numClasses)
{
    int b = blockIdx.x;
    if (b >= batchSize) return;

    const float* rowPred = predictions + (size_t)b * numClasses;
    const float* rowTgt = targets + (size_t)b * numClasses;

    int tid = threadIdx.x;
    float m = -INFINITY;
    float d = 0.0f;
    float shifted = 0.0f;
    float targetSum = 0.0f;
    int hasMaskedTarget = 0;
    int hasNaN = 0;

    for (int c = tid; c < numClasses; c += blockDim.x) {
        float v = rowPred[c];
        float rawT = rowTgt[c];
        float t = (rawT > 0.0f) ? rawT : 0.0f;
        if (isnan(v) || isnan(rawT)) {
            hasNaN = 1;
        } else if (v > -INFINITY) {
            if (v > m) {
                if (m != -INFINITY) {
                    float diff = m - v;
                    d *= __expf(diff);
                    if (targetSum > 0.0f) {
                        shifted += targetSum * diff;
                    }
                }
                m = v;
                d += 1.0f;
                targetSum += t;
            } else {
                d += __expf(v - m);
                if (t > 0.0f) {
                    shifted += t * (v - m);
                    targetSum += t;
                }
            }
        } else if (t > 0.0f) {
            hasMaskedTarget = 1;
            targetSum += t;
        }
    }

    // Warp-level reduction of (m, d, shifted, targetSum, hasMaskedTarget, hasNaN)
    unsigned int mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om = __shfl_down_sync(mask, m, offset);
        float od = __shfl_down_sync(mask, d, offset);
        float os = __shfl_down_sync(mask, shifted, offset);
        float ots = __shfl_down_sync(mask, targetSum, offset);
        int ohmt = __shfl_down_sync(mask, hasMaskedTarget, offset);
        int onan = __shfl_down_sync(mask, hasNaN, offset);
        hasMaskedTarget |= ohmt;
        hasNaN |= onan;
        if (om != -INFINITY) {
            if (m == -INFINITY) {
                m = om; d = od; shifted = os; targetSum = ots;
            } else if (om > m) {
                float diff = m - om;
                d = d * __expf(diff) + od;
                shifted = shifted + (targetSum > 0.0f ? targetSum * diff : 0.0f) + os;
                targetSum += ots;
                m = om;
            } else {
                float diff = om - m;
                d += od * __expf(diff);
                shifted += os + (ots > 0.0f ? ots * diff : 0.0f);
                targetSum += ots;
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_d[8];
    __shared__ float s_s[8];
    __shared__ float s_ts[8];
    __shared__ int s_hmt[8];
    __shared__ int s_nan[8];

    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        s_m[warp] = m;
        s_d[warp] = d;
        s_s[warp] = shifted;
        s_ts[warp] = targetSum;
        s_hmt[warp] = hasMaskedTarget;
        s_nan[warp] = hasNaN;
    }
    __syncthreads();

    if (warp == 0) {
        m = (lane < 8) ? s_m[lane] : -INFINITY;
        d = (lane < 8) ? s_d[lane] : 0.0f;
        shifted = (lane < 8) ? s_s[lane] : 0.0f;
        targetSum = (lane < 8) ? s_ts[lane] : 0.0f;
        hasMaskedTarget = (lane < 8) ? s_hmt[lane] : 0;
        hasNaN = (lane < 8) ? s_nan[lane] : 0;

        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float om = __shfl_down_sync(mask, m, offset);
            float od = __shfl_down_sync(mask, d, offset);
            float os = __shfl_down_sync(mask, shifted, offset);
            float ots = __shfl_down_sync(mask, targetSum, offset);
            int ohmt = __shfl_down_sync(mask, hasMaskedTarget, offset);
            int onan = __shfl_down_sync(mask, hasNaN, offset);
            hasMaskedTarget |= ohmt;
            hasNaN |= onan;
            if (om != -INFINITY) {
                if (m == -INFINITY) {
                    m = om; d = od; shifted = os; targetSum = ots;
                } else if (om > m) {
                    float diff = m - om;
                    d = d * __expf(diff) + od;
                    shifted = shifted + (targetSum > 0.0f ? targetSum * diff : 0.0f) + os;
                    targetSum += ots;
                    m = om;
                } else {
                    float diff = om - m;
                    d += od * __expf(diff);
                    shifted += os + (ots > 0.0f ? ots * diff : 0.0f);
                    targetSum += ots;
                }
            }
        }

        if (lane == 0) {
            loss[b] = hasNaN ? __int_as_float(0x7fc00000) : (hasMaskedTarget ? INFINITY : (logf(d) * targetSum - shifted));
        }
    }
}

// ============================================================================
// MSE Loss: mean((pred - target)^2) per sample
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void mse_loss(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ loss,
    int batchSize, int numFeatures)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batchSize) return;

    float sum_sq = 0.0f;
    for (int f = 0; f < numFeatures; f++) {
        float diff = predictions[b * numFeatures + f] - targets[b * numFeatures + f];
        sum_sq += diff * diff;
    }
    loss[b] = sum_sq / (float)numFeatures;
}

// ============================================================================
// Binary Cross-Entropy: -[t*log(p) + (1-t)*log(1-p)] per element
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void bce_loss(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ loss, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float p = fminf(fmaxf(predictions[idx], 1e-7f), 1.0f - 1e-7f);
    float t = targets[idx];
    loss[idx] = -(t * logf(p) + (1.0f - t) * logf(1.0f - p));
}

// ============================================================================
// Dropout mask generation using Philox PRNG
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void dropout_mask(
    float* __restrict__ mask, int size, float keepProb, unsigned long long seed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Philox PRNG
    unsigned int counter = (unsigned int)idx;
    unsigned int key = (unsigned int)(seed ^ (seed >> 32));
    unsigned long long product = (unsigned long long)counter * 0xCD9E8D57u;
    counter = (unsigned int)(product >> 32) ^ key ^ (unsigned int)product;
    product = (unsigned long long)counter * 0xCD9E8D57u;
    counter = (unsigned int)(product >> 32) ^ (key + 1u) ^ (unsigned int)product;

    float u = (float)(counter >> 8) * (1.0f / 16777216.0f);
    // Inverted dropout: scale by 1/keepProb so test-time doesn't need scaling
    // Guard against keepProb==0 (full dropout) to avoid division by zero
    float invKeep = (keepProb > 1e-7f) ? (1.0f / keepProb) : 0.0f;
    mask[idx] = (u < keepProb) ? invKeep : 0.0f;
}

// Shared CPU/GPU seeded dropout contract. All arithmetic before the final write is
// unsigned integer arithmetic, so compiler fast-math settings cannot change a decision.
extern ""C"" __global__ __launch_bounds__(256) void stateless_dropout_mask(
    float* __restrict__ mask, int size, unsigned int threshold, float scale, unsigned int seed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    unsigned int state = (unsigned int)idx * 747796405u + seed + 2891336453u;
    unsigned int word = ((state >> ((state >> 28) + 4u)) ^ state) * 277803737u;
    unsigned int sample = (word >> 22) ^ word;
    mask[idx] = sample < threshold ? 0.0f : scale;
}

// ============================================================================
// Gaussian noise generation
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void gaussian_noise(
    float* __restrict__ output, int size, float mean, float stdDev, unsigned long long seed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    unsigned int key = (unsigned int)(seed ^ (seed >> 32));
    unsigned int c1 = (unsigned int)(2 * idx);
    unsigned long long p1 = (unsigned long long)c1 * 0xCD9E8D57u;
    c1 = (unsigned int)(p1 >> 32) ^ key ^ (unsigned int)p1;
    p1 = (unsigned long long)c1 * 0xCD9E8D57u;
    c1 = (unsigned int)(p1 >> 32) ^ (key + 1u) ^ (unsigned int)p1;

    unsigned int c2 = (unsigned int)(2 * idx + 1);
    unsigned long long p2 = (unsigned long long)c2 * 0xCD9E8D57u;
    c2 = (unsigned int)(p2 >> 32) ^ (key + 2u) ^ (unsigned int)p2;
    p2 = (unsigned long long)c2 * 0xCD9E8D57u;
    c2 = (unsigned int)(p2 >> 32) ^ (key + 3u) ^ (unsigned int)p2;

    float u1 = (float)(c1 >> 8) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f);
    float u2 = (float)(c2 >> 8) * (1.0f / 16777216.0f);

    float z = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265358979323846f * u2);
    output[idx] = mean + stdDev * z;
}

// ============================================================================
// L1 Loss: mean(|pred - target|) per sample
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void l1_loss(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ loss,
    int batchSize, int numFeatures)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batchSize) return;

    float sum_abs = 0.0f;
    for (int f = 0; f < numFeatures; f++) {
        float diff = predictions[b * numFeatures + f] - targets[b * numFeatures + f];
        sum_abs += fabsf(diff);
    }
    loss[b] = sum_abs / (float)numFeatures;
}

// ============================================================================
// Huber Loss: smooth L1 that transitions from L2 to L1 at delta
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void huber_loss(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ loss,
    int batchSize, int numFeatures, float delta)
{
    int b = blockIdx.x;
    if (b >= batchSize) return;

    int baseIdx = b * numFeatures;
    float sum = 0.0f;
    for (int f = threadIdx.x; f < numFeatures; f += blockDim.x) {
        float diff = predictions[baseIdx + f] - targets[baseIdx + f];
        float abs_diff = fabsf(diff);
        sum += (abs_diff <= delta) ? (0.5f * diff * diff) : (delta * (abs_diff - 0.5f * delta));
    }

    // Warp-shuffle + shared memory reduction across 256 threads (8 warps)
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    __shared__ float warpSums[8];
    int lane = threadIdx.x & 31;
    int warpId = threadIdx.x >> 5;
    if (lane == 0) warpSums[warpId] = sum;
    __syncthreads();

    if (warpId == 0) {
        float val = (lane < 8) ? warpSums[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xffffffff, val, offset);
        if (lane == 0)
            loss[b] = val / (float)numFeatures;
    }
}

// ============================================================================
// BCE with Logits Loss: sigmoid cross-entropy (numerically stable)
// max(x,0) - x*t + log(1+exp(-|x|))
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void bce_with_logits_loss(
    const float* __restrict__ logits,
    const float* __restrict__ targets,
    float* __restrict__ loss, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = logits[idx];
    float t = targets[idx];
    float abs_x = fabsf(x);
    loss[idx] = fmaxf(x, 0.0f) - x * t + log1pf(expf(-abs_x));
}

// ============================================================================
// NLL Loss: -log_probs[target_class] per sample (sparse targets)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void nll_loss(
    const float* __restrict__ logProbs,
    const float* __restrict__ targets,
    float* __restrict__ loss,
    int batchSize, int numClasses)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batchSize) return;

    // targets holds class indices as float VALUES (3.0f == class 3), matching
    // CpuEngine.TensorNLLLoss which does (int)targetValue. This kernel declared them as
    // `const int*` and so reinterpreted the float BIT PATTERN (1.0f -> 1065353216), which is
    // always out of range, so every element took the else branch and the GPU returned 0.
    //
    // Same partial rollout as the SELU >= fix: #775 corrected this on OpenCL (whose kernel
    // carries the identical explanation) and Metal, but CUDA was never updated — the registry
    // case still records it as FIXED (#775) while forward parity measured
    // maxAbs 4.102E+00 @[0] a=4.1015635 b=0, i.e. the CPU loss against a GPU zero.
    int targetClass = (int)targets[b];
    loss[b] = (targetClass >= 0 && targetClass < numClasses)
        ? -logProbs[b * numClasses + targetClass] : 0.0f;
}

// ============================================================================
// KL Divergence Loss: target * (log(target) - input) per element
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void kl_div_loss(
    const float* __restrict__ input,
    const float* __restrict__ target,
    float* __restrict__ loss, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float t = target[idx];
    loss[idx] = (t > 0.0f) ? t * (logf(t) - input[idx]) : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void kl_div_loss_reduce_sum(
    const float* __restrict__ input,
    const float* __restrict__ target,
    float* __restrict__ partialSums,
    int size)
{
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float sum = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < size; idx += stride) {
        float t = target[idx];
        if (t > 0.0f) {
            sum += t * (logf(t) - input[idx]);
        }
    }
    sdata[tid] = sum;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partialSums[blockIdx.x] = sdata[0];
    }
}

// ============================================================================
// Cosine Similarity: dot(a,b) / (||a|| * ||b||) per batch
// Uses warp-level reduction for high-performance dot products
// ============================================================================

extern ""C"" __global__ void cosine_similarity_batch(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ output,
    int batchSize, int dim)
{
    int batch = blockIdx.x;
    if (batch >= batchSize) return;

    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int base_idx = batch * dim;

    float local_dot = 0.0f, local_normA = 0.0f, local_normB = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float va = a[base_idx + i];
        float vb = b[base_idx + i];
        local_dot += va * vb;
        local_normA += va * va;
        local_normB += vb * vb;
    }

    // Reduce within block using shared memory
    smem[tid] = local_dot;
    smem[tid + blockDim.x] = local_normA;
    smem[tid + 2 * blockDim.x] = local_normB;
    __syncthreads();

    for (int s_active = blockDim.x, s = (blockDim.x + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (tid < s && tid + s < s_active) {
            smem[tid] += smem[tid + s];
            smem[tid + blockDim.x] += smem[tid + blockDim.x + s];
            smem[tid + 2 * blockDim.x] += smem[tid + 2 * blockDim.x + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float dot = smem[0];
        float norm = sqrtf(smem[blockDim.x]) * sqrtf(smem[2 * blockDim.x]) + 1e-8f;
        output[batch] = dot / norm;
    }
}

// ============================================================================
// MSE Loss backward: 2*(pred - target) / N
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void mse_loss_backward(
    const float* __restrict__ gradOutput,
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ gradInput,
    int size, float inv_n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = gradOutput[0] * 2.0f * (predictions[idx] - targets[idx]) * inv_n;
}

// ============================================================================
// L1 Loss backward: sign(pred - target) / N
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void l1_loss_backward(
    const float* __restrict__ gradOutput,
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ gradInput,
    int size, float inv_n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predictions[idx] - targets[idx];
    float s = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
    gradInput[idx] = gradOutput[0] * s * inv_n;
}

// ============================================================================
// Huber Loss backward: d/dpred = (|diff| <= delta) ? diff/N : delta*sign(diff)/N
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void huber_loss_backward(
    const float* __restrict__ gradOutput,
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ gradInput,
    int size, float inv_n, float delta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predictions[idx] - targets[idx];
    float abs_diff = fabsf(diff);
    float grad = (abs_diff <= delta) ? diff : (delta * ((diff > 0.0f) ? 1.0f : -1.0f));
    gradInput[idx] = gradOutput[0] * grad * inv_n;
}

// ============================================================================
// BCE with Logits backward: sigmoid(logits) - targets
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void bce_with_logits_backward(
    const float* __restrict__ gradOutput,
    const float* __restrict__ logits,
    const float* __restrict__ targets,
    float* __restrict__ gradInput,
    int size, float inv_n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float sig = 1.0f / (1.0f + expf(-logits[idx]));
    gradInput[idx] = gradOutput[0] * (sig - targets[idx]) * inv_n;
}

// ============================================================================
// Fused Single-Pass Scalar Loss Reduction Kernels (Warp-Shuffle + Grid-Stride)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void mse_loss_reduce_sum(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ partialSums,
    int size)
{
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float sum = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < size; idx += stride) {
        float diff = predictions[idx] - targets[idx];
        sum += diff * diff;
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    __shared__ float warpSums[8];
    int lane = tid & 31;
    int warpId = tid >> 5;
    if (lane == 0) warpSums[warpId] = sum;
    __syncthreads();

    if (warpId == 0) {
        float val = (lane < 8) ? warpSums[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xffffffff, val, offset);
        if (lane == 0)
            partialSums[blockIdx.x] = val;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void huber_loss_reduce_sum(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ partialSums,
    int size, float delta)
{
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float halfDelta = 0.5f * delta;
    float sum = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < size; idx += stride) {
        float diff = predictions[idx] - targets[idx];
        float abs_diff = fabsf(diff);
        sum += (abs_diff <= delta) ? (0.5f * diff * diff) : (delta * (abs_diff - halfDelta));
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    __shared__ float warpSums[8];
    int lane = tid & 31;
    int warpId = tid >> 5;
    if (lane == 0) warpSums[warpId] = sum;
    __syncthreads();

    if (warpId == 0) {
        float val = (lane < 8) ? warpSums[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xffffffff, val, offset);
        if (lane == 0)
            partialSums[blockIdx.x] = val;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void bce_with_logits_loss_reduce_sum(
    const float* __restrict__ logits,
    const float* __restrict__ targets,
    float* __restrict__ partialSums,
    int size)
{
    int tid = threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float sum = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < size; idx += stride) {
        float x = logits[idx];
        float t = targets[idx];
        sum += fmaxf(x, 0.0f) - x * t + log1pf(expf(-fabsf(x)));
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    __shared__ float warpSums[8];
    int lane = tid & 31;
    int warpId = tid >> 5;
    if (lane == 0) warpSums[warpId] = sum;
    __syncthreads();

    if (warpId == 0) {
        float val = (lane < 8) ? warpSums[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xffffffff, val, offset);
        if (lane == 0)
            partialSums[blockIdx.x] = val;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_loss_row_reduce(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ loss,
    int batchSize, int numClasses)
{
    int b = blockIdx.x;
    if (b >= batchSize) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int rowOffset = b * numClasses;
    __shared__ float warpBuf[8];
    __shared__ float sMax;

    // Pass 1: row max
    float localMax = -INFINITY;
    for (int c = tid; c < numClasses; c += blockDim.x)
        localMax = fmaxf(localMax, predictions[rowOffset + c]);
    for (int offset = 16; offset > 0; offset >>= 1)
        localMax = fmaxf(localMax, __shfl_down_sync(0xffffffff, localMax, offset));
    if (lane == 0) warpBuf[warpId] = localMax;
    __syncthreads();
    if (warpId == 0) {
        float v = (lane < 8) ? warpBuf[lane] : -INFINITY;
        for (int offset = 4; offset > 0; offset >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
        if (lane == 0) sMax = v;
    }
    __syncthreads();
    float maxVal = sMax;

    // Pass 2: sumExp, shifted, targetSum in a single coalesced pass.
    // Skip non-positive targets to match cross_entropy_loss_warp_vec4 / TensorCrossEntropyLoss
    // and avoid 0 * -INFINITY = NaN for masked logits.
    float sumExp = 0.0f, shifted = 0.0f, targetSum = 0.0f;
    for (int c = tid; c < numClasses; c += blockDim.x) {
        float d = predictions[rowOffset + c] - maxVal;
        float t = targets[rowOffset + c];
        sumExp += expf(d);
        if (t > 0.0f) {
            shifted += t * d;
            targetSum += t;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumExp += __shfl_down_sync(0xffffffff, sumExp, offset);
        shifted += __shfl_down_sync(0xffffffff, shifted, offset);
        targetSum += __shfl_down_sync(0xffffffff, targetSum, offset);
    }
    __shared__ float warpShifted[8];
    __shared__ float warpTarget[8];
    if (lane == 0) {
        warpBuf[warpId] = sumExp;
        warpShifted[warpId] = shifted;
        warpTarget[warpId] = targetSum;
    }
    __syncthreads();
    if (warpId == 0) {
        float se = (lane < 8) ? warpBuf[lane] : 0.0f;
        float sh = (lane < 8) ? warpShifted[lane] : 0.0f;
        float ts = (lane < 8) ? warpTarget[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            se += __shfl_down_sync(0xffffffff, se, offset);
            sh += __shfl_down_sync(0xffffffff, sh, offset);
            ts += __shfl_down_sync(0xffffffff, ts, offset);
        }
        if (lane == 0)
            loss[b] = (ts > 0.0f) ? (logf(se) * ts - sh) : 0.0f;
    }
}

// Warp-per-row register-cached float4 CrossEntropy loss (numClasses % 4 == 0 && numClasses <= 1024).
// Note: HIP shares this CUDA kernel source via HipKernelSourceCompatibility; OpenCL, Metal, Vulkan,
// and WebGPU currently fall back to their existing cross_entropy_loss/backward kernels and can
// adopt warp/subgroup vec4 variants in a follow-up backend parity pass.
extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_loss_warp_vec4(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ loss,
    int batchSize, int numClasses)
{
    long long warpId = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= (long long)batchSize) return;

    int vecN = numClasses >> 2;
    long long rowOff = warpId * numClasses;
    const float4* __restrict__ p4 = reinterpret_cast<const float4*>(predictions + rowOff);
    const float4* __restrict__ t4 = reinterpret_cast<const float4*>(targets + rowOff);

    float4 pCache[8];
    float localMax = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = lane + (k << 5);
        if (i < vecN) {
            float4 p = p4[i];
            pCache[k] = p;
            localMax = fmaxf(localMax, fmaxf(fmaxf(p.x, p.y), fmaxf(p.z, p.w)));
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffff, localMax, offset));

    // A target that is zero or negative adds nothing; a NaN target passes the test and makes the row NaN.
    float sumExp = 0.0f, shifted = 0.0f, targetSum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = lane + (k << 5);
        if (i < vecN) {
            float4 p = pCache[k];
            float4 t = t4[i];
            float d0 = p.x - localMax, d1 = p.y - localMax, d2 = p.z - localMax, d3 = p.w - localMax;
            sumExp += (expf(d0) + expf(d1)) + (expf(d2) + expf(d3));
            if (!(t.x <= 0.0f)) { shifted += t.x * d0; targetSum += t.x; }
            if (!(t.y <= 0.0f)) { shifted += t.y * d1; targetSum += t.y; }
            if (!(t.z <= 0.0f)) { shifted += t.z * d2; targetSum += t.z; }
            if (!(t.w <= 0.0f)) { shifted += t.w * d3; targetSum += t.w; }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumExp += __shfl_xor_sync(0xffffffff, sumExp, offset);
        shifted += __shfl_xor_sync(0xffffffff, shifted, offset);
        targetSum += __shfl_xor_sync(0xffffffff, targetSum, offset);
    }
    if (lane == 0)
        loss[warpId] = (targetSum == 0.0f) ? 0.0f : (logf(sumExp) * targetSum - shifted);
}

extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_loss_clamped_row_reduce(
    const float* __restrict__ predictions,
    const float* __restrict__ targets,
    float* __restrict__ loss,
    int batchSize, int numClasses)
{
    int b = blockIdx.x;
    if (b >= batchSize) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int rowOffset = b * numClasses;
    __shared__ float warpBuf[8];
    __shared__ float sMax;

    // Pass 1: row max
    float localMax = -INFINITY;
    for (int c = tid; c < numClasses; c += blockDim.x)
        localMax = fmaxf(localMax, predictions[rowOffset + c]);
    for (int offset = 16; offset > 0; offset >>= 1)
        localMax = fmaxf(localMax, __shfl_down_sync(0xffffffff, localMax, offset));
    if (lane == 0) warpBuf[warpId] = localMax;
    __syncthreads();
    if (warpId == 0) {
        float v = (lane < 8) ? warpBuf[lane] : -INFINITY;
        for (int offset = 4; offset > 0; offset >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
        if (lane == 0) sMax = v;
    }
    __syncthreads();
    float maxVal = sMax;

    // Pass 2: sumExp, shifted, targetSum with targets clamped to >= 0 (matches TensorCrossEntropyLoss)
    float sumExp = 0.0f, shifted = 0.0f, targetSum = 0.0f;
    for (int c = tid; c < numClasses; c += blockDim.x) {
        float d = predictions[rowOffset + c] - maxVal;
        float t = fmaxf(targets[rowOffset + c], 0.0f);
        sumExp += expf(d);
        shifted += t * d;
        targetSum += t;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumExp += __shfl_down_sync(0xffffffff, sumExp, offset);
        shifted += __shfl_down_sync(0xffffffff, shifted, offset);
        targetSum += __shfl_down_sync(0xffffffff, targetSum, offset);
    }
    __shared__ float warpShifted[8];
    __shared__ float warpTarget[8];
    if (lane == 0) {
        warpBuf[warpId] = sumExp;
        warpShifted[warpId] = shifted;
        warpTarget[warpId] = targetSum;
    }
    __syncthreads();
    if (warpId == 0) {
        float se = (lane < 8) ? warpBuf[lane] : 0.0f;
        float sh = (lane < 8) ? warpShifted[lane] : 0.0f;
        float ts = (lane < 8) ? warpTarget[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            se += __shfl_down_sync(0xffffffff, se, offset);
            sh += __shfl_down_sync(0xffffffff, sh, offset);
            ts += __shfl_down_sync(0xffffffff, ts, offset);
        }
        if (lane == 0)
            loss[b] = (ts > 0.0f) ? (logf(se) * ts - sh) : 0.0f;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void scalar_mean_from_partials(
    const float* __restrict__ partialSums,
    float* __restrict__ outputScalar,
    int count, float invTotal)
{
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < count; i += blockDim.x)
        sum += partialSums[i];

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    __shared__ float warpSums[8];
    int lane = tid & 31;
    int warpId = tid >> 5;
    if (lane == 0) warpSums[warpId] = sum;
    __syncthreads();

    if (warpId == 0) {
        float val = (lane < 8) ? warpSums[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xffffffff, val, offset);
        if (lane == 0)
            outputScalar[0] = val * invTotal;
    }
}
";
    }

    public static string[] GetKernelNames()
    {
        return
        [
            "cross_entropy_loss",
            "cross_entropy_loss_block",
            "mse_loss",
            "bce_loss",
            "dropout_mask",
            "stateless_dropout_mask",
            "gaussian_noise",
            // New loss kernels
            "l1_loss",
            "huber_loss",
            "bce_with_logits_loss",
            "nll_loss",
            "kl_div_loss",
            "kl_div_loss_reduce_sum",
            "cosine_similarity_batch",
            // Loss backward kernels
            "mse_loss_backward",
            "l1_loss_backward",
            "huber_loss_backward",
            "bce_with_logits_backward",
            // Fused scalar loss reduction kernels
            "mse_loss_reduce_sum",
            "huber_loss_reduce_sum",
            "bce_with_logits_loss_reduce_sum",
            "cross_entropy_loss_row_reduce",
            "cross_entropy_loss_warp_vec4",
            "cross_entropy_loss_clamped_row_reduce",
            "scalar_mean_from_partials"
        ];
    }
}
