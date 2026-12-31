// Copyright (c) CrowdTrainer LLC. All rights reserved.
// HIP neural network kernels - activation gradients, loss functions, optimizers.

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

internal static class HipNeuralNetKernels
{
    public static string GetSource()
    {
        // Note: hiprtc provides device intrinsics built-in, no includes needed
        return ExactFloatKernels.Cuda + global::AiDotNet.Tensors.Engines.Compilation.GeneratedKernels.GeneratedKernelUtf8.Decode(@"
// 1 - beta^t without cancellation (see CudaOptimizerKernels.bias_correction).
__device__ __forceinline__ float hip_nn_bias_correction(float beta, float t)
{
    // beta = 0 (a valid Adam setting): 1 - 0^t = 1 for t >= 1, without relying on log(0) = -inf.
    if (beta <= 0.0f) return 1.0f;
    return -expm1f(t * log1pf(-(1.0f - beta)));
}
// HIP RTC Compatibility - no includes needed, device intrinsics are built-in
#ifndef INFINITY
#define INFINITY __builtin_huge_valf()
#endif

// ===========================================================================
// ACTIVATION GRADIENT KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void relu_backward(
    const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = input[idx] > 0.0f ? gradOutput[idx] : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void sigmoid_backward(
    const float* gradOutput, const float* output, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float s = output[idx];
    gradInput[idx] = gradOutput[idx] * s * (1.0f - s);
}

extern ""C"" __global__ __launch_bounds__(256) void tanh_backward(
    const float* gradOutput, const float* output, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float t = output[idx];
    gradInput[idx] = gradOutput[idx] * (1.0f - t * t);
}

extern ""C"" __global__ __launch_bounds__(256) void gelu_backward(
    const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const float sqrt2OverPi = 0.7978845608f;
    const float coeff = 0.044715f;
    float x = input[idx];
    float x3 = x * x * x;
    float inner = sqrt2OverPi * (x + coeff * x3);
    float tanhVal = tanhf(inner);
    float sech2 = 1.0f - tanhVal * tanhVal;
    float dinnerDx = sqrt2OverPi * (1.0f + 3.0f * coeff * x * x);
    float grad = 0.5f * (1.0f + tanhVal) + 0.5f * x * sech2 * dinnerDx;
    gradInput[idx] = gradOutput[idx] * grad;
}

extern ""C"" __global__ __launch_bounds__(256) void softmax_backward(
    const float* gradOutput, const float* output, float* gradInput, int batchSize, int features)
{
    int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batchSize) return;

    int baseIdx = batch * features;
    float dot = 0.0f;
    for (int f = 0; f < features; f++) {
        dot += gradOutput[baseIdx + f] * output[baseIdx + f];
    }
    for (int f = 0; f < features; f++) {
        int idx = baseIdx + f;
        gradInput[idx] = output[idx] * (gradOutput[idx] - dot);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void leaky_relu(
    const float* input, float* output, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x >= 0.0f ? x : alpha * x;
}

extern ""C"" __global__ __launch_bounds__(256) void leaky_relu_backward(
    const float* gradOutput, const float* input, float* gradInput, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = input[idx] > 0.0f ? gradOutput[idx] : alpha * gradOutput[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void elu(
    const float* input, float* output, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x >= 0.0f ? x : alpha * expm1f(x);
}

extern ""C"" __global__ __launch_bounds__(256) void elu_backward(
    const float* gradOutput, const float* input, const float* output, float* gradInput, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    gradInput[idx] = x > 0.0f ? gradOutput[idx] : gradOutput[idx] * (output[idx] + alpha);
}

extern ""C"" __global__ __launch_bounds__(256) void silu(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float sig = 1.0f / (1.0f + expf(-x));
    output[idx] = x * sig;
}

extern ""C"" __global__ __launch_bounds__(256) void swish_backward(
    const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float sig = 1.0f / (1.0f + expf(-x));
    float swishVal = x * sig;
    gradInput[idx] = gradOutput[idx] * (swishVal + sig * (1.0f - swishVal));
}

extern ""C"" __global__ __launch_bounds__(256) void mish(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float sp = logf(1.0f + expf(x));
    output[idx] = x * tanhf(sp);
}

// Softplus is defined once, as softplus_vector in HipActivationKernels (what HipBackend.Softplus launches).

extern ""C"" __global__ __launch_bounds__(256) void hardswish(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float relu6 = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f);
    output[idx] = x * relu6 / 6.0f;
}

// ===========================================================================
// LOSS FUNCTION KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_loss(
    const float* predictions, const float* targets, float* loss,
    int batchSize, int numClasses)
{
    int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batchSize) return;

    // CONTRACT (as CUDA, OpenCL and CpuEngine): `predictions` are logits and `targets` dense; the row loss is
    // -sum(t * log_softmax(row)). This was -sum(t * log(pred)), the probability-input loss CUDA had already corrected.
    int baseIdx = batch * numClasses;
    float maxVal = -INFINITY;
    for (int c = 0; c < numClasses; c++) maxVal = fmaxf(maxVal, predictions[baseIdx + c]);
    float sumExp = 0.0f;
    for (int c = 0; c < numClasses; c++) sumExp += expf(predictions[baseIdx + c] - maxVal);
    // -sum(t * (logit - max)) + log(sumExp) * sum(t): fast math may fold (logit - max) - log(sumExp) back into logit - (max + log(sumExp)); summing t * (logit - max) and t apart keeps the normalizer.
    float shifted = 0.0f, targetSum = 0.0f;
    for (int c = 0; c < numClasses; c++) {
        shifted += targets[baseIdx + c] * (predictions[baseIdx + c] - maxVal);
        targetSum += targets[baseIdx + c];
    }
    loss[batch] = logf(sumExp) * targetSum - shifted;
}

extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_backward(
    const float* predictions, const float* targets, float* gradInput,
    int batchSize, int numClasses)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    if (b >= batchSize) return;

    // CONTRACT (as CUDA, OpenCL and CpuEngine.CrossEntropyBackward): `predictions` are LOGITS and `targets` is dense
    // [batch, classes]; the gradient is (softmax - target) / batchSize.
    // 1 block (256 threads) per batch row: O(batchSize * numClasses) instead of O(batchSize * numClasses^2).
    int rowOffset = b * numClasses;
    __shared__ float sbuf[256];

    float localMax = -INFINITY;
    for (int i = tid; i < numClasses; i += 256)
        localMax = fmaxf(localMax, predictions[rowOffset + i]);
    sbuf[tid] = localMax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sbuf[tid] = fmaxf(sbuf[tid], sbuf[tid + s]);
        __syncthreads();
    }
    float maxVal = sbuf[0];
    __syncthreads();

    float localSum = 0.0f;
    for (int i = tid; i < numClasses; i += 256)
        localSum += expf(predictions[rowOffset + i] - maxVal);
    sbuf[tid] = localSum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sbuf[tid] += sbuf[tid + s];
        __syncthreads();
    }
    float invSum = 1.0f / sbuf[0];
    float invBatch = 1.0f / (float)batchSize;

    for (int i = tid; i < numClasses; i += 256) {
        int idx = rowOffset + i;
        float softmax = expf(predictions[idx] - maxVal) * invSum;
        gradInput[idx] = (softmax - targets[idx]) * invBatch;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void bce_loss(
    const float* predictions, const float* targets, float* loss, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float p = fmaxf(fminf(predictions[idx], 1.0f - 1e-7f), 1e-7f);
    float t = targets[idx];
    loss[idx] = -(t * logf(p) + (1.0f - t) * logf(1.0f - p));
}

extern ""C"" __global__ __launch_bounds__(256) void bce_backward(
    const float* predictions, const float* targets, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float p = fmaxf(fminf(predictions[idx], 1.0f - 1e-7f), 1e-7f);
    float t = targets[idx];
    gradInput[idx] = (p - t) / (p * (1.0f - p) * (float)size);
}

extern ""C"" __global__ __launch_bounds__(256) void mse_loss_elementwise(
    const float* predictions, const float* targets, float* loss, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float diff = predictions[idx] - targets[idx];
    loss[idx] = diff * diff;
}

extern ""C"" __global__ __launch_bounds__(256) void mse_backward(
    const float* predictions, const float* targets, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    gradInput[idx] = 2.0f * (predictions[idx] - targets[idx]) / (float)size;
}

extern ""C"" __global__ __launch_bounds__(256) void smooth_l1_loss(
    const float* predictions, const float* targets, float* loss,
    int size, float beta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float diff = fabsf(predictions[idx] - targets[idx]);
    loss[idx] = diff < beta ? 0.5f * diff * diff / beta : diff - 0.5f * beta;
}

extern ""C"" __global__ __launch_bounds__(256) void smooth_l1_backward(
    const float* predictions, const float* targets, float* gradInput,
    int size, float beta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float diff = predictions[idx] - targets[idx];
    float absDiff = fabsf(diff);
    float grad;
    if (absDiff < beta) {
        grad = diff / beta;
    } else {
        grad = diff > 0.0f ? 1.0f : -1.0f;
    }
    gradInput[idx] = grad / (float)size;
}

// ---------------------------------------------------------------------------
// Triplet Loss (for metric learning)
// Formula: loss = max(0, ||anchor - positive||² - ||anchor - negative||² + margin)
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void triplet_loss(
    const float* anchor, const float* positive, const float* negative,
    float* loss, int batchSize, int embeddingDim, float margin)
{
    int tripletIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tripletIdx >= batchSize) return;

    int offset = tripletIdx * embeddingDim;

    // Compute squared distances
    float posDist2 = 0.0f;
    float negDist2 = 0.0f;
    for (int j = 0; j < embeddingDim; j++) {
        float diffPos = anchor[offset + j] - positive[offset + j];
        float diffNeg = anchor[offset + j] - negative[offset + j];
        posDist2 += diffPos * diffPos;
        negDist2 += diffNeg * diffNeg;
    }

    // max(0, pos_dist² - neg_dist² + margin)
    loss[tripletIdx] = fmaxf(0.0f, posDist2 - negDist2 + margin);
}

extern ""C"" __global__ __launch_bounds__(256) void triplet_loss_backward(
    const float* anchor, const float* positive, const float* negative,
    float* gradAnchor, float* gradPositive, float* gradNegative,
    int batchSize, int embeddingDim, float margin)
{
    int tripletIdx = blockIdx.x;
    int tid = threadIdx.x;
    if (tripletIdx >= batchSize) return;

    int offset = tripletIdx * embeddingDim;

    // First, compute squared distances (one thread computes, others wait)
    __shared__ float posDist2;
    __shared__ float negDist2;
    __shared__ int isActive;

    if (tid == 0) {
        posDist2 = 0.0f;
        negDist2 = 0.0f;
        for (int j = 0; j < embeddingDim; j++) {
            float diffPos = anchor[offset + j] - positive[offset + j];
            float diffNeg = anchor[offset + j] - negative[offset + j];
            posDist2 += diffPos * diffPos;
            negDist2 += diffNeg * diffNeg;
        }
        isActive = (posDist2 - negDist2 + margin) > 0.0f ? 1 : 0;
    }
    __syncthreads();

    float scale = 2.0f / (float)batchSize;

    // Stride loop to handle embeddingDim > blockDim.x (max 1024)
    for (int featureIdx = tid; featureIdx < embeddingDim; featureIdx += blockDim.x) {
        int globalIdx = offset + featureIdx;
        if (isActive) {
            float diffPos = anchor[globalIdx] - positive[globalIdx];
            float diffNeg = anchor[globalIdx] - negative[globalIdx];

            // d_loss/d_anchor = 2*(anchor - positive) - 2*(anchor - negative)
            gradAnchor[globalIdx] = scale * (diffPos - diffNeg);
            // d_loss/d_positive = -2*(anchor - positive)
            gradPositive[globalIdx] = -scale * diffPos;
            // d_loss/d_negative = 2*(anchor - negative)
            gradNegative[globalIdx] = scale * diffNeg;
        } else {
            gradAnchor[globalIdx] = 0.0f;
            gradPositive[globalIdx] = 0.0f;
            gradNegative[globalIdx] = 0.0f;
        }
    }
}

// ===========================================================================
// ADDITIONAL LOSS KERNELS
// ===========================================================================

// Per-sample Huber loss over [batchSize, numFeatures] (mean over features), as CUDA's loss_forward module. HipBackend's
// HuberLoss(predictions, targets, loss, batchSize, numFeatures, delta) launched huber_loss with these six arguments
// while the only kernel of that name was the elementwise one taking (predicted, actual, output, delta, size).
extern ""C"" __global__ __launch_bounds__(256) void huber_loss(
    const float* predictions, const float* targets, float* loss, int batchSize, int numFeatures, float delta)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    if (b >= batchSize) return;
    __shared__ float sdata[256];
    int rowOffset = b * numFeatures;
    float sum = 0.0f;
    for (int f = tid; f < numFeatures; f += 256) {
        float diff = predictions[rowOffset + f] - targets[rowOffset + f];
        float absDiff = fabsf(diff);
        sum += (absDiff <= delta) ? (0.5f * diff * diff) : (delta * (absDiff - 0.5f * delta));
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) loss[b] = sdata[0] / (float)numFeatures;
}

extern ""C"" __global__ __launch_bounds__(256) void variance_axis_rows(
    const float* input, float* output, int outerSize, int reduceSize)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= outerSize) return;
    int baseIdx = row * reduceSize;
    float mean = 0.0f, m2 = 0.0f, count = 0.0f;
    for (int j = tid; j < reduceSize; j += 256) {
        float x = input[baseIdx + j];
        count += 1.0f;
        float delta = x - mean;
        mean += delta / count;
        m2 += delta * (x - mean);
    }
    __shared__ float s_mean[256];
    __shared__ float s_m2[256];
    __shared__ float s_cnt[256];
    s_mean[tid] = mean; s_m2[tid] = m2; s_cnt[tid] = count;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float cA = s_cnt[tid], cB = s_cnt[tid + s];
            if (cB > 0.0f) {
                if (cA == 0.0f) {
                    s_mean[tid] = s_mean[tid + s];
                    s_m2[tid] = s_m2[tid + s];
                    s_cnt[tid] = cB;
                } else {
                    float cAB = cA + cB;
                    float delta = s_mean[tid + s] - s_mean[tid];
                    s_mean[tid] += delta * (cB / cAB);
                    s_m2[tid] += s_m2[tid + s] + delta * delta * (cA * cB / cAB);
                    s_cnt[tid] = cAB;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) output[row] = s_m2[0] / (float)reduceSize;
}

extern ""C"" __global__ __launch_bounds__(256) void std_axis_rows(
    const float* input, float* output, int outerSize, int reduceSize)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= outerSize) return;
    int baseIdx = row * reduceSize;
    float mean = 0.0f, m2 = 0.0f, count = 0.0f;
    for (int j = tid; j < reduceSize; j += 256) {
        float x = input[baseIdx + j];
        count += 1.0f;
        float delta = x - mean;
        mean += delta / count;
        m2 += delta * (x - mean);
    }
    __shared__ float s_mean[256];
    __shared__ float s_m2[256];
    __shared__ float s_cnt[256];
    s_mean[tid] = mean; s_m2[tid] = m2; s_cnt[tid] = count;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float cA = s_cnt[tid], cB = s_cnt[tid + s];
            if (cB > 0.0f) {
                if (cA == 0.0f) {
                    s_mean[tid] = s_mean[tid + s];
                    s_m2[tid] = s_m2[tid + s];
                    s_cnt[tid] = cB;
                } else {
                    float cAB = cA + cB;
                    float delta = s_mean[tid + s] - s_mean[tid];
                    s_mean[tid] += delta * (cB / cAB);
                    s_m2[tid] += s_m2[tid + s] + delta * delta * (cA * cB / cAB);
                    s_cnt[tid] = cAB;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) output[row] = sqrtf(s_m2[0] / (float)reduceSize);
}

extern ""C"" __global__ __launch_bounds__(256) void huber_loss_elementwise(const float* predicted, const float* actual, float* output, float delta, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    float abs_diff = fabsf(diff);
    output[idx] = (abs_diff <= delta) ? 0.5f * diff * diff : delta * (abs_diff - 0.5f * delta);
}

extern ""C"" __global__ __launch_bounds__(256) void huber_gradient(const float* predicted, const float* actual, float* gradient, float delta, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    gradient[idx] = (fabsf(diff) <= delta) ? diff : delta * ((diff > 0.0f) ? 1.0f : -1.0f);
}

extern ""C"" __global__ __launch_bounds__(256) void focal_loss(const float* predicted, const float* actual, float* output, float alpha, float gamma, float epsilon, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(fminf(predicted[idx], 1.0f - epsilon), epsilon);
    output[idx] = alpha * powf(1.0f - pred, gamma) * actual[idx] * (-logf(pred));
}

extern ""C"" __global__ __launch_bounds__(256) void focal_gradient(const float* predicted, const float* actual, float* gradient, float alpha, float gamma, float epsilon, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(fminf(predicted[idx], 1.0f - epsilon), epsilon);
    float focal_weight = powf(1.0f - pred, gamma);
    float d_focal = gamma * powf(1.0f - pred, gamma - 1.0f);
    gradient[idx] = alpha * actual[idx] * (d_focal * logf(pred) - focal_weight / pred);
}

extern ""C"" __global__ __launch_bounds__(256) void mae_loss(const float* predicted, const float* actual, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = fabsf(predicted[idx] - actual[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void mae_gradient(const float* predicted, const float* actual, float* gradient, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    gradient[idx] = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
}

extern ""C"" __global__ __launch_bounds__(256) void log_cosh_loss(const float* predicted, const float* actual, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // Numerically stable: log(cosh(x)) = |x| + log1p(exp(-2|x|)) - log(2)
    // This avoids overflow that occurs with coshf(x) for |x| > ~20
    float x = predicted[idx] - actual[idx];
    float ax = fabsf(x);
    output[idx] = ax + log1pf(expf(-2.0f * ax)) - 0.69314718056f;
}

extern ""C"" __global__ __launch_bounds__(256) void log_cosh_gradient(const float* predicted, const float* actual, float* gradient, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // Gradient of log(cosh(x)) is tanh(x), but guard for large inputs
    float x = predicted[idx] - actual[idx];
    gradient[idx] = (fabsf(x) > 20.0f) ? copysignf(1.0f, x) : tanhf(x);
}

extern ""C"" __global__ __launch_bounds__(256) void quantile_loss(const float* predicted, const float* actual, float* output, float quantile, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = actual[idx] - predicted[idx];
    output[idx] = (diff > 0.0f) ? quantile * diff : -(1.0f - quantile) * diff;
}

extern ""C"" __global__ __launch_bounds__(256) void quantile_gradient(const float* predicted, const float* actual, float* gradient, float quantile, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradient[idx] = (actual[idx] > predicted[idx]) ? -quantile : (1.0f - quantile);
}

extern ""C"" __global__ __launch_bounds__(256) void hinge_loss(const float* predicted, const float* actual, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = fmaxf(0.0f, 1.0f - actual[idx] * predicted[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void hinge_gradient(const float* predicted, const float* actual, float* gradient, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradient[idx] = (actual[idx] * predicted[idx] < 1.0f) ? -actual[idx] : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void squared_hinge_loss(const float* predicted, const float* actual, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float margin = fmaxf(0.0f, 1.0f - actual[idx] * predicted[idx]);
    output[idx] = margin * margin;
}

extern ""C"" __global__ __launch_bounds__(256) void squared_hinge_gradient(const float* predicted, const float* actual, float* gradient, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradient[idx] = -2.0f * actual[idx] * fmaxf(0.0f, 1.0f - actual[idx] * predicted[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void poisson_loss(const float* predicted, const float* actual, float* output, float epsilon, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(predicted[idx], epsilon);
    output[idx] = pred - actual[idx] * logf(pred);
}

extern ""C"" __global__ __launch_bounds__(256) void poisson_gradient(const float* predicted, const float* actual, float* gradient, float epsilon, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(predicted[idx], epsilon);
    gradient[idx] = 1.0f - actual[idx] / pred;
}

extern ""C"" __global__ __launch_bounds__(256) void exponential_loss(const float* predicted, const float* actual, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = expf(-actual[idx] * predicted[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void exponential_gradient(const float* predicted, const float* actual, float* gradient, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradient[idx] = -actual[idx] * expf(-actual[idx] * predicted[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void modified_huber_loss(const float* predicted, const float* actual, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float z = actual[idx] * predicted[idx];
    if (z >= 1.0f) output[idx] = 0.0f;
    else if (z >= -1.0f) { float t = 1.0f - z; output[idx] = t * t; }
    else output[idx] = -4.0f * z;
}

extern ""C"" __global__ __launch_bounds__(256) void modified_huber_gradient(const float* predicted, const float* actual, float* gradient, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float z = actual[idx] * predicted[idx];
    if (z >= 1.0f) gradient[idx] = 0.0f;
    else if (z >= -1.0f) gradient[idx] = -2.0f * actual[idx] * (1.0f - z);
    else gradient[idx] = -4.0f * actual[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void categorical_cross_entropy_loss(const float* predicted, const float* actual, float* output, float epsilon, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = -actual[idx] * logf(fmaxf(predicted[idx], epsilon));
}

extern ""C"" __global__ __launch_bounds__(256) void categorical_cross_entropy_gradient(const float* predicted, const float* actual, float* gradient, float epsilon, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradient[idx] = -actual[idx] / fmaxf(predicted[idx], epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void charbonnier_loss(const float* predicted, const float* actual, float* output, float epsilon, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    output[idx] = sqrtf(diff * diff + epsilon * epsilon) - epsilon;
}

extern ""C"" __global__ __launch_bounds__(256) void charbonnier_gradient(const float* predicted, const float* actual, float* gradient, float epsilon, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    gradient[idx] = diff / sqrtf(diff * diff + epsilon * epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void elastic_net_loss(const float* predicted, const float* actual, float* output, float l1_weight, float l2_weight, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    float pred = predicted[idx];
    output[idx] = diff * diff + l1_weight * fabsf(pred) + l2_weight * pred * pred;
}

extern ""C"" __global__ __launch_bounds__(256) void elastic_net_gradient(const float* predicted, const float* actual, float* gradient, float l1_weight, float l2_weight, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    float pred = predicted[idx];
    float sign_pred = (pred > 0.0f) ? 1.0f : ((pred < 0.0f) ? -1.0f : 0.0f);
    gradient[idx] = 2.0f * diff + l1_weight * sign_pred + 2.0f * l2_weight * pred;
}

// Contrastive Loss
// Contrastive loss (Hadsell et al.) over [batchSize, embeddingDim] embeddings, one thread per sample:
// L_b = (1 - y_b) * 0.5 * D^2 + y_b * 0.5 * max(0, margin - D)^2 with D = ||pred1_b - pred2_b||_2 (label 0 = similar,
// 1 = dissimilar). The previous kernel was elementwise (pred[idx] as a 1-D sample, label[idx] per element) and took
// (margin, size) while the backend passed (batchSize, embeddingDim, margin): margin got batchSize's bits as a float and
// the bound became embeddingDim, so it wrote past the batchSize-element output whenever embeddingDim > batchSize.
extern ""C"" __global__ __launch_bounds__(256) void contrastive_loss(
    const float* pred1, const float* pred2, const float* label, float* output,
    int batchSize, int embeddingDim, float margin)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batchSize) return;
    const float* p1 = pred1 + (long long)b * embeddingDim;
    const float* p2 = pred2 + (long long)b * embeddingDim;
    float distSq = 0.0f;
    for (int d = 0; d < embeddingDim; d++) { float diff = p1[d] - p2[d]; distSq += diff * diff; }
    float l = label[b];
    float marginDiff = fmaxf(0.0f, margin - sqrtf(distSq));
    output[b] = (1.0f - l) * 0.5f * distSq + l * 0.5f * marginDiff * marginDiff;
}

// Gradient of the batch mean of contrastive_loss, one thread per sample (the distance is per sample, so an element
// thread cannot compute it; the old kernel also read label[] at element indices past batchSize).
extern ""C"" __global__ __launch_bounds__(256) void contrastive_loss_backward(
    const float* pred1, const float* pred2, const float* label,
    float* grad1, float* grad2, int batchSize, int embeddingDim, float margin)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batchSize) return;
    long long base = (long long)b * embeddingDim;
    float distSq = 0.0f;
    for (int d = 0; d < embeddingDim; d++) { float diff = pred1[base + d] - pred2[base + d]; distSq += diff * diff; }
    float dist = sqrtf(distSq);
    float l = label[b];
    float scale = 1.0f / (float)batchSize;
    // d/dpred1 of 0.5*D^2 is diff; of 0.5*max(0, m - D)^2 it is -(m - D) * diff / D while m > D.
    float coeff = (1.0f - l);
    float marginDiff = margin - dist;
    if (marginDiff > 0.0f && dist > 1e-7f) coeff -= l * marginDiff / dist;
    coeff *= scale;
    for (int d = 0; d < embeddingDim; d++)
    {
        float g = coeff * (pred1[base + d] - pred2[base + d]);
        grad1[base + d] = g;
        grad2[base + d] = -g;
    }
}

// ===========================================================================
// UTILITY KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void clamp(
    const float* input, float* output, float minVal, float maxVal, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // The CPU clamp (ExactFloatKernels): x < lo ? lo : x, then above hi -> hi, on the bit patterns. NaN propagates.
    output[idx] = xf_clampf(x, minVal, maxVal);
}

extern ""C"" __global__ __launch_bounds__(256) void l2_norm_squared(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x * x;
}

extern ""C"" __global__ __launch_bounds__(256) void scale(
    const float* input, float* output, float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = input[idx] * scalar;
}

extern ""C"" __global__ __launch_bounds__(256) void copy_buffer(const float* src, float* dst, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    dst[idx] = src[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void fill_buffer(float* dst, float value, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    dst[idx] = value;
}

// ===========================================================================
// COMPARISON KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void greater_than(
    const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    C[idx] = xf_gtf(A[idx], B[idx]); // exact on the bits: fast math flushed subnormals in the float compare
}

extern ""C"" __global__ __launch_bounds__(256) void less_than(
    const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    C[idx] = xf_ltf(A[idx], B[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void equals(
    const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // IEEE equality on the bit patterns, as CUDA's equals: the 1e-6 tolerance this used counted near-equal values as
    // equal and +inf == +inf as unequal (inf - inf is NaN).
    C[idx] = xf_eq(__float_as_uint(A[idx]), __float_as_uint(B[idx])) ? 1.0f : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void where_cond(
    const float* condition, const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    C[idx] = xf_selectf(condition[idx], A[idx], B[idx]); // condition != 0 on the bits; operands passed through
}

// ===========================================================================
// STATISTICS KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void compute_mean_var(
    const float* input, float* mean, float* variance, int batchSize, int features)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= features) return;

    float sum = 0.0f;
    for (int b = 0; b < batchSize; b++) {
        sum += input[b * features + f];
    }
    float m = sum / (float)batchSize;
    mean[f] = m;

    float varSum = 0.0f;
    for (int b = 0; b < batchSize; b++) {
        float diff = input[b * features + f] - m;
        varSum += diff * diff;
    }
    variance[f] = varSum / (float)batchSize;
}

// Max along the last axis of [outerSize, axisSize]: the CPU ReduceMax scan, exact on the bit patterns
// (ExactFloatKernels). From -inf, a value is taken only when strictly greater, so the first of equal maxima (-0 before
// +0) is kept. A NaN anywhere in the row is the row's result, as for NumPy and PyTorch.
extern ""C"" __global__ __launch_bounds__(256) void max_axis(
    const float* input, float* output, int outerSize, int axisSize)
{
    int outer = blockIdx.x * blockDim.x + threadIdx.x;
    if (outer >= outerSize) return;

    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)outer * axisSize;
    unsigned int best = 0xFF800000u;
    for (int i = 0; i < axisSize; i++) {
        if (xf_isnan(row[i])) { best = row[i]; break; }
        if (xf_gt(row[i], best)) best = row[i];
    }
    output[outer] = __uint_as_float(best);
}

// The CPU arg-max scan, exact on the bit patterns: start at the first element and move only on a strictly greater
// value, so the first of equal maxima wins, a later NaN is skipped and a leading NaN is kept.
extern ""C"" __global__ __launch_bounds__(256) void argmax_axis(
    const float* input, float* indices, int outerSize, int axisSize)
{
    int outer = blockIdx.x * blockDim.x + threadIdx.x;
    if (outer >= outerSize) return;

    if (axisSize <= 0) { indices[outer] = 0.0f; return; }
    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)outer * axisSize;
    unsigned int best = row[0];
    int maxIdx = 0;
    for (int i = 1; i < axisSize; i++) {
        unsigned int val = row[i];
        if (xf_gt(val, best)) {
            best = val;
            maxIdx = i;
        }
    }
    indices[outer] = (float)maxIdx;
}

// The CPU arg-min scan, as argmax_axis with a strictly smaller value.
extern ""C"" __global__ __launch_bounds__(256) void argmin_axis(
    const float* input, float* indices, int outerSize, int axisSize)
{
    int outer = blockIdx.x * blockDim.x + threadIdx.x;
    if (outer >= outerSize) return;

    if (axisSize <= 0) { indices[outer] = 0.0f; return; }
    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)outer * axisSize;
    unsigned int best = row[0];
    int minIdx = 0;
    for (int i = 1; i < axisSize; i++) {
        unsigned int val = row[i];
        if (xf_lt(val, best)) {
            best = val;
            minIdx = i;
        }
    }
    indices[outer] = (float)minIdx;
}

// argmax_axis / argmin_axis on wide rows: one 256-thread block per row instead of one thread per row. A single thread
// scanning a 49,152-wide vocabulary row took ~3 ms (the whole B=1 decode step's budget); the block reduces it in a few
// microseconds. Same answer as the scan, bit-exact: a leading NaN wins (nothing compares greater than it); otherwise
// the first index of the extreme over the non-NaN values, compared as exact bit keys (xf_key), so ties go to the
// smaller index and later NaNs are skipped. Each thread keeps the first extreme of its strided slice; merging two
// candidates takes the strictly better key, else the smaller index - associative, so the tree gives the scan's result.
extern ""C"" __global__ __launch_bounds__(256) void arg_extreme_axis_rows(
    const float* input, float* indices, int outerSize, int axisSize, int findMin)
{
    __shared__ int sKey[256];
    __shared__ int sIdx[256];
    int outer = blockIdx.x;
    if (outer >= outerSize) return;
    int tid = threadIdx.x;
    if (axisSize <= 0) { if (tid == 0) indices[outer] = 0.0f; return; }
    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)outer * axisSize;
    if (xf_isnan(row[0])) { if (tid == 0) indices[outer] = 0.0f; return; }

    // The max of key' = findMin ? -key : key. |xf_key| <= 0x7F800000, so the negation cannot overflow.
    bool have = false;
    int bestKey = 0, bestIdx = 0;
    for (long long i = tid; i < axisSize; i += blockDim.x) {
        unsigned int v = row[i];
        if (xf_isnan(v)) continue;
        int key = findMin ? -xf_key(v) : xf_key(v);
        if (!have || key > bestKey) { have = true; bestKey = key; bestIdx = (int)i; }
    }
    sKey[tid] = have ? bestKey : (int)0x80000000;   // INT_MIN: below every finite or infinite key
    sIdx[tid] = have ? bestIdx : 0x7FFFFFFF;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int k2 = sKey[tid + stride], i2 = sIdx[tid + stride];
            if (k2 > sKey[tid] || (k2 == sKey[tid] && i2 < sIdx[tid])) { sKey[tid] = k2; sIdx[tid] = i2; }
        }
        __syncthreads();
    }
    if (tid == 0) indices[outer] = (float)sIdx[0];
}


// ===========================================================================
// OPTIMIZER KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void sgd_step(
    float* param, const float* gradient, float* velocity,
    float learningRate, float momentum, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float v = momentum * velocity[idx] + grad;
    velocity[idx] = v;
    param[idx] -= learningRate * v;
}

extern ""C"" __global__ __launch_bounds__(256) void adam_step(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int t, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    // Guard against t==0 which causes division by zero
    int safe_t = t < 1 ? 1 : t;
    float mHat = mVal / (hip_nn_bias_correction(beta1, (float)safe_t));
    float vHat = vVal / (hip_nn_bias_correction(beta2, (float)safe_t));

    param[idx] -= learningRate * mHat / (sqrtf(vHat) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void adamw_step(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int t, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    // Guard against t==0 which causes division by zero
    int safe_t = t < 1 ? 1 : t;
    float mHat = mVal / (hip_nn_bias_correction(beta1, (float)safe_t));
    float vHat = vVal / (hip_nn_bias_correction(beta2, (float)safe_t));

    // AdamW: decoupled weight decay
    param[idx] -= learningRate * (mHat / (sqrtf(vHat) + epsilon) + weightDecay * param[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void rmsprop_step(
    float* param, const float* gradient, float* squaredAvg,
    float learningRate, float rho, float epsilon, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Update moving average of squared gradients
    float sqAvg = rho * squaredAvg[idx] + (1.0f - rho) * grad * grad;
    squaredAvg[idx] = sqAvg;

    // Update parameters
    param[idx] -= learningRate * grad / (sqrtf(sqAvg) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void adagrad_step(
    float* param, const float* gradient, float* accumulatedGrad,
    float learningRate, float epsilon, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Accumulate squared gradients
    float accum = accumulatedGrad[idx] + grad * grad;
    accumulatedGrad[idx] = accum;

    // Update parameters
    param[idx] -= learningRate * grad / (sqrtf(accum) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void nag_step(
    float* param, const float* gradient, float* velocity,
    float learningRate, float momentum, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Nesterov Accelerated Gradient (NAG):
    // Standard formulation matching PyTorch's Nesterov momentum:
    // v_t = momentum * v_{t-1} + grad
    // param = param - lr * (grad + momentum * v_t)
    float v = velocity[idx];
    float vNew = momentum * v + grad;
    velocity[idx] = vNew;

    // NAG update: apply gradient with lookahead via momentum
    param[idx] -= learningRate * (grad + momentum * vNew);
}

// LARS (Layer-wise Adaptive Rate Scaling) optimizer
// Reference: Large Batch Training of Convolutional Networks (You et al., 2017)
// Requires precomputed layer-wise norms: weightNorm = ||w||_2, gradNorm = ||g||_2
// Local learning rate: lr_local = trustCoeff * weightNorm / (gradNorm + weightDecay * weightNorm + eps)
extern ""C"" __global__ __launch_bounds__(256) void lars_step(
    float* param, const float* gradient, float* velocity,
    float learningRate, float momentum, float weightDecay, float trustCoeff,
    float weightNorm, float gradNorm, float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float p = param[idx];

    // Compute LARS local learning rate from precomputed layer norms
    float localLr = learningRate;
    if (weightNorm > 0.0f && gradNorm > 0.0f) {
        float denom = gradNorm + weightDecay * weightNorm + epsilon;
        localLr = learningRate * trustCoeff * weightNorm / denom;
    }

    // Apply weight decay to gradient
    if (weightDecay > 0.0f) {
        grad += weightDecay * p;
    }

    // Update velocity with momentum (SGD with momentum)
    float v = momentum * velocity[idx] + localLr * grad;
    velocity[idx] = v;

    // Update parameters
    param[idx] = p - v;
}

extern ""C"" __global__ __launch_bounds__(256) void lamb_step(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, float trustRatio, int t, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float p = param[idx];

    // Adam-like moment updates
    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    // Bias correction
    // Guard against t==0 which causes division by zero
    int safe_t = t < 1 ? 1 : t;
    float mHat = mVal / (hip_nn_bias_correction(beta1, (float)safe_t));
    float vHat = vVal / (hip_nn_bias_correction(beta2, (float)safe_t));

    // LAMB: Adam update direction with weight decay
    float adamUpdate = mHat / (sqrtf(vHat) + epsilon);
    float update = adamUpdate + weightDecay * p;

    // Apply LAMB trust ratio to scale the update
    param[idx] = p - learningRate * trustRatio * update;
}

// Vanilla SGD update (no momentum)
extern ""C"" __global__ __launch_bounds__(256) void sgd_update(
    float* param, const float* gradient,
    float learningRate, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    param[idx] -= learningRate * grad;
}

// AdaDelta optimizer update
extern ""C"" __global__ __launch_bounds__(256) void adadelta_update(
    float* param, const float* gradient, float* accumGrad, float* accumUpdate,
    float rho, float epsilon, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float ag = rho * accumGrad[idx] + (1.0f - rho) * grad * grad;
    accumGrad[idx] = ag;

    float rmsUpdate = sqrtf(accumUpdate[idx] + epsilon);
    float rmsGrad = sqrtf(ag + epsilon);
    float update = (rmsUpdate / rmsGrad) * grad;

    accumUpdate[idx] = rho * accumUpdate[idx] + (1.0f - rho) * update * update;

    param[idx] -= update;
}

// AMSGrad optimizer update
extern ""C"" __global__ __launch_bounds__(256) void amsgrad_update(
    float* param, const float* gradient, float* m, float* v, float* vMax,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Guard against step==0 to prevent division-by-zero in bias correction
    int safe_step = (step < 1) ? 1 : step;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = vVal;

    float vMaxVal = fmaxf(vMax[idx], vVal);
    vMax[idx] = vMaxVal;

    float beta1PowBc = hip_nn_bias_correction(beta1, (float)safe_step);
    float beta2PowBc = hip_nn_bias_correction(beta2, (float)safe_step);
    float mHat = mVal / beta1PowBc;
    float vMaxHat = vMaxVal / beta2PowBc;

    param[idx] -= learningRate * mHat / (sqrtf(vMaxHat) + epsilon);
}

// AdaMax optimizer update
extern ""C"" __global__ __launch_bounds__(256) void adamax_update(
    float* param, const float* gradient, float* m, float* u,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Guard against step==0 to prevent division-by-zero in bias correction
    int safe_step = (step < 1) ? 1 : step;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    float uVal = fmaxf(beta2 * u[idx], fabsf(grad));
    u[idx] = uVal;

    float biasCorrection = hip_nn_bias_correction(beta1, (float)safe_step);

    param[idx] -= (learningRate / biasCorrection) * mVal / (uVal + epsilon);
}

// Lion optimizer update
extern ""C"" __global__ __launch_bounds__(256) void lion_update(
    float* param, const float* gradient, float* m,
    float learningRate, float beta1, float beta2, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float mVal = m[idx];

    float interp = beta1 * mVal + (1.0f - beta1) * grad;
    float update = (interp > 0.0f) ? 1.0f : ((interp < 0.0f) ? -1.0f : 0.0f);

    m[idx] = beta2 * mVal + (1.0f - beta2) * grad;

    if (weightDecay > 0.0f) {
        update += weightDecay * param[idx];
    }

    param[idx] -= learningRate * update;
}

// Nadam optimizer update
extern ""C"" __global__ __launch_bounds__(256) void nadam_update(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Guard against step==0 to prevent division-by-zero in bias correction
    int safe_step = (step < 1) ? 1 : step;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = vVal;

    float beta1PowBc = hip_nn_bias_correction(beta1, (float)safe_step);
    float beta1PowNextBc = hip_nn_bias_correction(beta1, (float)(safe_step + 1));
    float beta2PowBc = hip_nn_bias_correction(beta2, (float)safe_step);
    float vHat = vVal / beta2PowBc;

    // Nadam (Dozat 2016, Alg. 2, constant mu = beta1): the momentum look-ahead uses the NEXT step's bias
    // correction (1 - beta1^(t+1)), the current gradient this step's (1 - beta1^t). Matches PyTorch NAdam at
    // constant momentum and FusedOptimizer.NadamUpdateSimd.
    float mNesterov = beta1 * mVal / beta1PowNextBc + (1.0f - beta1) * grad / beta1PowBc;

    param[idx] -= learningRate * mNesterov / (sqrtf(vHat) + epsilon);
}

// FTRL optimizer update
extern ""C"" __global__ __launch_bounds__(256) void ftrl_update(
    float* param, const float* gradient, float* z, float* n,
    float learningRate, float l1Reg, float l2Reg, float beta, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float nVal = n[idx];
    float zVal = z[idx];
    float pVal = param[idx];

    float nNew = nVal + grad * grad;
    n[idx] = nNew;

    float sigma = (sqrtf(nNew) - sqrtf(nVal)) / learningRate;

    zVal = zVal + grad - sigma * pVal;
    z[idx] = zVal;

    float zSign = (zVal > 0.0f) ? 1.0f : ((zVal < 0.0f) ? -1.0f : 0.0f);
    float zAbs = fabsf(zVal);

    if (zAbs <= l1Reg) {
        param[idx] = 0.0f;
    } else {
        float denom = (beta + sqrtf(nNew)) / learningRate + l2Reg;
        param[idx] = -zSign * (zAbs - l1Reg) / denom;
    }
}

// ===========================================================================
// ADDITIONAL OPTIMIZER KERNELS
// ===========================================================================

// Proximal Gradient Descent with L1 regularization
extern ""C"" __global__ __launch_bounds__(256) void proximal_gradient_step(
    float* param, const float* gradient, 
    float learningRate, float l1Lambda, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float p = param[idx] - learningRate * gradient[idx];
    // Soft thresholding for L1 regularization
    float threshold = l1Lambda * learningRate;
    if (p > threshold) {
        param[idx] = p - threshold;
    } else if (p < -threshold) {
        param[idx] = p + threshold;
    } else {
        param[idx] = 0.0f;
    }
}

// Conjugate Gradient update
extern ""C"" __global__ __launch_bounds__(256) void conjugate_gradient_step(
    float* param, float* direction, const float* gradient, 
    float* prevGradient, float beta, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    direction[idx] = -gradient[idx] + beta * direction[idx];
    param[idx] += alpha * direction[idx];
    prevGradient[idx] = gradient[idx];
}

// ---------------------------------------------------------------------------
// L-BFGS Two-Loop Recursion GPU Kernels
// ---------------------------------------------------------------------------
// These kernels provide GPU-accelerated primitives for L-BFGS optimization.
// The host orchestrates the sequential two-loop algorithm by calling these
// kernels in order. Each kernel is fully parallelized on GPU.
//
// Algorithm (host orchestration):
// 1. lbfgs_copy_vector: q = gradient
// 2. Backward loop (i = m-1 down to 0):
//    a. lbfgs_dot_product_reduce: compute s[i]·q, store in partial sums
//    b. Host: alpha[i] = rho[i] * dot_result
//    c. lbfgs_axpy: q = q - alpha[i] * y[i]
// 3. lbfgs_scale_vector: r = gamma * q (initial Hessian scaling)
// 4. Forward loop (i = 0 to m-1):
//    a. lbfgs_dot_product_reduce: compute y[i]·r
//    b. Host: beta = rho[i] * dot_result
//    c. lbfgs_axpy: r = r + (alpha[i] - beta) * s[i]
// 5. lbfgs_apply_direction: param = param - lr * r
// ---------------------------------------------------------------------------

// Copy vector: dst = src (used for q = gradient initialization)
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_copy_vector(
    const float* src, float* dst, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    dst[idx] = src[idx];
}

// Parallel reduction for dot product
// Computes partial sums that must be summed on host or with another kernel
// blockPartials[blockIdx.x] = sum of a[i]*b[i] for this block's elements
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_dot_product_reduce(
    const float* a, const float* b, float* blockPartials, int size)
{
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load and compute product, or 0 if out of bounds
    sdata[tid] = (idx < size) ? (a[idx] * b[idx]) : 0.0f;
    __syncthreads();

    // Parallel reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write this block's partial sum
    if (tid == 0) {
        blockPartials[blockIdx.x] = sdata[0];
    }
}

// Final reduction of block partial sums to single value
// Call with 1 block; handles numBlocks > blockDim.x via strided loop
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_reduce_partials(
    const float* blockPartials, float* result, int numBlocks)
{
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;

    // Each thread accumulates multiple partials if numBlocks > blockDim.x
    // This handles the case where we have more partial blocks than threads
    float sum = 0.0f;
    for (int i = tid; i < numBlocks; i += blockDim.x) {
        sum += blockPartials[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    // Parallel reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[0] = sdata[0];
    }
}

// AXPY operation: y = y + alpha * x
// Used for q = q - alpha[i] * y[i] (with negative alpha)
// and r = r + (alpha[i] - beta) * s[i]
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_axpy(
    float* y, const float* x, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    y[idx] = y[idx] + alpha * x[idx];
}

// Scale and copy: dst = gamma * src
// Used for initial Hessian scaling: r = gamma * q
// where gamma = (s·y)/(y·y) for scaled identity initial Hessian
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_scale_vector(
    const float* src, float* dst, float gamma, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    dst[idx] = gamma * src[idx];
}

// Apply final L-BFGS direction to parameters
// param = param - learningRate * direction
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_apply_direction(
    float* param, const float* direction, float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    param[idx] = param[idx] - learningRate * direction[idx];
}

// Compute rho[i] = 1 / (y[i]·s[i]) for history storage
// This is computed once when adding to history
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_compute_rho(
    const float* dotProduct, float* rho)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float dot = dotProduct[0];
        // Guard against division by zero
        rho[0] = (fabsf(dot) > 1e-10f) ? (1.0f / dot) : 0.0f;
    }
}

// Update history buffers s[newest] = x_new - x_old, y[newest] = g_new - g_old
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_update_history(
    float* s_newest, float* y_newest,
    const float* x_new, const float* x_old,
    const float* g_new, const float* g_old,
    int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    s_newest[idx] = x_new[idx] - x_old[idx];
    y_newest[idx] = g_new[idx] - g_old[idx];
}

// BFGS update using diagonal Hessian approximation
// Note: Full BFGS requires O(n²) memory for dense Hessian inverse. This diagonal
// approximation enables efficient GPU parallelization while preserving per-parameter
// curvature scaling. For full matrix BFGS, use L-BFGS with two-loop recursion.
extern ""C"" __global__ __launch_bounds__(256) void bfgs_step(
    float* param, const float* gradient, const float* invHessianDiag,
    float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Diagonal quasi-Newton: x = x - lr * diag(H^-1) * g
    param[idx] -= learningRate * invHessianDiag[idx] * gradient[idx];
}

// Levenberg-Marquardt with damping
extern ""C"" __global__ __launch_bounds__(256) void levenberg_marquardt_step(
    float* param, const float* gradient, const float* hessianDiag,
    float lambda, float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    // Damped update: (H + λI)^-1 * g
    float dampedHess = hessianDiag[idx] + lambda;
    param[idx] -= learningRate * gradient[idx] / (dampedHess + 1e-8f);
}

// Trust Region update using diagonal Hessian approximation
// Uses per-parameter trust region constraint for GPU-parallel execution.
// Each parameter's step is independently bounded by trustRadius.
extern ""C"" __global__ __launch_bounds__(256) void trust_region_step(
    float* param, const float* gradient, const float* hessianDiag,
    float trustRadius, float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float hess = hessianDiag[idx];

    // Newton step with diagonal Hessian: step = -H^-1 * g
    float step = -grad / (hess + 1e-8f);

    // Apply per-parameter trust region constraint
    float stepMag = fabsf(step);
    if (stepMag > trustRadius) {
        step = (step / stepMag) * trustRadius;
    }

    param[idx] += learningRate * step;
}

// ADMM (Alternating Direction Method of Multipliers)
extern ""C"" __global__ __launch_bounds__(256) void admm_step(
    float* param, const float* gradient, float* dual, 
    const float* consensus, float rho, float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    // ADMM primal update: minimize f(x) + (rho/2)||x - z + u||^2
    float augmentedGrad = gradient[idx] + rho * (param[idx] - consensus[idx] + dual[idx]);
    param[idx] -= learningRate * augmentedGrad;
    
    // Dual update: u = u + (x - z)
    dual[idx] += param[idx] - consensus[idx];
}

// Newton's Method using diagonal Hessian approximation
// Uses per-parameter curvature (diagonal elements) for GPU-parallel second-order optimization.
// Damping parameter prevents instability when Hessian diagonal is near zero or negative.
extern ""C"" __global__ __launch_bounds__(256) void newton_method_step(
    float* param, const float* gradient, const float* hessianDiag,
    float learningRate, float damping, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Damped Newton step: x = x - lr * g / (H_ii + damping)
    float hess = hessianDiag[idx];
    param[idx] -= learningRate * gradient[idx] / (hess + damping);
}

// DFP (Davidon-Fletcher-Powell) - diagonal approximation
extern ""C"" __global__ __launch_bounds__(256) void dfp_step(
    float* param, const float* gradient, const float* invHessianDiag,
    float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    // DFP update with diagonal approximation
    param[idx] -= learningRate * invHessianDiag[idx] * gradient[idx];
}

// Coordinate Descent (per-coordinate update)
// This kernel should be launched with <<<1, 1>>> since it updates a single coordinate
extern ""C"" __global__ __launch_bounds__(256) void coordinate_descent_step(
    float* param, const float* gradient,
    int coordinate, float learningRate, int size)
{
    // Only allow the first thread to execute to prevent data race
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (coordinate >= size) return;
    param[coordinate] -= learningRate * gradient[coordinate];
}

// ===========================================================================
// DROPOUT AND EMBEDDING KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void dropout_dotnet_random_serial(
    const float* input, float* output, float* mask, int size, float rate, int seed, int training)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (!training || rate <= 0.0f) { for (int i = 0; i < size; ++i) { mask[i] = 1.0f; output[i] = input[i]; } return; }
    if (rate >= 1.0f) { for (int i = 0; i < size; ++i) { mask[i] = 0.0f; output[i] = 0.0f; } return; }
    int seedArray[56]; for (int i = 0; i < 56; ++i) seedArray[i] = 0;
    int mj = 161803398 - seed, mk = 1; seedArray[55] = mj;
    for (int i = 1; i < 55; ++i) { int ii = (21 * i) % 55; seedArray[ii] = mk; mk = mj - mk; if (mk < 0) mk += 2147483647; mj = seedArray[ii]; }
    for (int pass = 1; pass < 5; ++pass) for (int i = 1; i < 56; ++i) { seedArray[i] -= seedArray[1 + (i + 30) % 55]; if (seedArray[i] < 0) seedArray[i] += 2147483647; }
    int inext = 0, inextp = 21; float scale = 1.0f / (1.0f - rate);
    for (int i = 0; i < size; ++i) { if (++inext >= 56) inext = 1; if (++inextp >= 56) inextp = 1; int sample = seedArray[inext] - seedArray[inextp]; if (sample == 2147483647) --sample; if (sample < 0) sample += 2147483647; seedArray[inext] = sample; bool keep = ((double)sample / 2147483647.0) > (double)rate; mask[i] = keep ? scale : 0.0f; output[i] = keep ? input[i] * scale : 0.0f; }
}

extern ""C"" __global__ __launch_bounds__(256) void dropout_forward(
    const float* input, float* output, const float* mask,
    float scale, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = input[idx] * mask[idx] * scale;
}

// The mask holds the inverted-dropout scale for kept units (0 for dropped ones), as on OpenCL and Metal, so the
// gradient is gradOutput * mask with no further scaling.
extern ""C"" __global__ __launch_bounds__(256) void dropout_backward(
    const float* gradOutput, const float* mask, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = gradOutput[idx] * mask[idx];
}

// IMPORTANT: Caller MUST ensure indices[i] >= 0 and < vocabSize to avoid undefined behavior.
// Negative indices will wrap around; out-of-bounds access causes memory corruption.
extern ""C"" __global__ __launch_bounds__(256) void embedding_forward(
    const int* indices, const float* embeddingTable, float* output,
    int numIndices, int embeddingDim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numIndices) return;

    // Note: idx must be validated by caller to be within [0, vocabSize)
    // We clamp negative values to 0 as a defensive measure
    int idx = indices[i];
    if (idx < 0) idx = 0;  // Defensive: prevent negative index wrapping
    for (int d = 0; d < embeddingDim; d++) {
        output[i * embeddingDim + d] = embeddingTable[idx * embeddingDim + d];
    }
}

// HIP AllocateIntBuffer uploads true int32 (see HipBackend.AllocateIntBuffer(int[])).
// Declaring indices as int* (not float*) ensures correct reads; the prior signature
// of const float* with a (int) cast would float-interpret the int's bit pattern
// (denormal for small ints) and truncate to 0 — a long-standing bug surfaced by
// PR #390 review (issue #382).
extern ""C"" __global__ __launch_bounds__(256) void embedding_backward(
    const float* gradOutput, const int* indices, float* gradEmbedding,
    int numIndices, int embeddingDim, int vocabSize)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numIndices) return;

    int idx = indices[i];
    if (idx < 0 || idx >= vocabSize) return;
    for (int d = 0; d < embeddingDim; d++) {
        // NON-DETERMINISTIC (issue #382); see embedding_backward_deterministic below.
        atomicAdd(&gradEmbedding[idx * embeddingDim + d], gradOutput[i * embeddingDim + d]);
    }
}

// Embedding backward — bit-deterministic variant (issue #382).
// One thread per (v, d) output cell scans numIndices in fixed ascending order.
extern ""C"" __global__ __launch_bounds__(256) void embedding_backward_deterministic(
    const float* gradOutput, const int* indices, float* gradEmbedding,
    int numIndices, int embeddingDim, int vocabSize)
{
    int v = blockIdx.y * blockDim.y + threadIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocabSize || d >= embeddingDim) return;

    float sum = 0.0f;
    for (int i = 0; i < numIndices; i++) {
        if (indices[i] == v) {
            sum += gradOutput[i * embeddingDim + d];
        }
    }
    // Plain assignment: this launch owns every (v, d) cell, so overwriting keeps
    // the kernel self-contained on reused buffers (no requirement that the caller
    // zero gradEmbedding first).
    gradEmbedding[v * embeddingDim + d] = sum;
}

// ===========================================================================
// TRANSPOSE KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void transpose_2d(
    const float* A, float* B, int rows, int cols)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || col >= cols) return;
    B[col * rows + row] = A[row * cols + col];
}

__device__ __forceinline__ void batched_transpose_at(
    const float* A, float* B, int batch, int rows, int cols, int gridStrideZ)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int b = gridStrideZ;

    if (col >= cols || row >= rows || b >= batch) return;

    int inIdx = b * rows * cols + row * cols + col;
    int outIdx = b * cols * rows + col * rows + row;
    B[outIdx] = A[inIdx];
}
extern ""C"" __global__ __launch_bounds__(256) void batched_transpose(
    const float* A, float* B, int batch, int rows, int cols)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch; gridStrideZ += gridDim.z)
        batched_transpose_at(A, B, batch, rows, cols, gridStrideZ);
}

// Every element of every tensor multiplied by the device scalar *scale; one block per chunk.
extern ""C"" __global__ __launch_bounds__(256) void multi_tensor_scale_by_device_scalar(
    const unsigned long long* ptrs, const int* sizes, const int* chunkTensor, const int* chunkStart, const float* scale)
{
    int t = chunkTensor[blockIdx.x];
    int i = chunkStart[blockIdx.x] + threadIdx.x;
    if (i < sizes[t]) ((float*)ptrs[t])[i] *= *scale;
}
// Rectangular N-d slice in one launch (rank <= 8), the HIP twin of CUDA's rect_slice_nd. scatter == 0 reads
// full[start : start + length] into slice; scatter != 0 writes slice back into that window. The metadata rides in
// a by-value parameter struct, so no device metadata buffer is needed.
struct RectSliceMeta { int rank; int total; int outDims[8]; int fullStrides[8]; int starts[8]; };
extern ""C"" __global__ __launch_bounds__(256) void rect_slice_nd(
    float* full, float* slice, RectSliceMeta m, int scatter)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m.total) return;
    int remaining = idx;
    int offset = 0;
    for (int d = m.rank - 1; d >= 0; d--)
    {
        int c = remaining % m.outDims[d];
        remaining /= m.outDims[d];
        offset += (m.starts[d] + c) * m.fullStrides[d];
    }
    if (scatter) full[offset] = slice[idx];
    else slice[idx] = full[offset];
}
extern ""C"" __global__ __launch_bounds__(256) void permute_general(
    const float* input, float* output,
    const int* inputStrides, const int* outputStrides, const int* permutation,
    int ndims, int totalSize)
{
    int outIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (outIdx >= totalSize) return;

    int remaining = outIdx;
    int inputIdx = 0;
    int outCoords[8];

    for (int d = 0; d < ndims; d++)
    {
        outCoords[d] = remaining / outputStrides[d];
        remaining = remaining % outputStrides[d];
    }

    for (int d = 0; d < ndims; d++)
    {
        int inputDim = permutation[d];
        inputIdx += outCoords[d] * inputStrides[inputDim];
    }

    output[outIdx] = input[inputIdx];
}

// ===========================================================================
// LSTM KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void lstm_cell_forward(
    const float* gates,
    const float* cellPrev,
    float* cellNext,
    float* hiddenNext,
    float* gateActivations,
    int batchSize, int hiddenSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / hiddenSize;
    int h = idx % hiddenSize;
    int gateOffset = b * 4 * hiddenSize;

    float gi = gates[gateOffset + h];
    float gf = gates[gateOffset + hiddenSize + h];
    float gg = gates[gateOffset + 2 * hiddenSize + h];
    float go = gates[gateOffset + 3 * hiddenSize + h];

    float i = 1.0f / (1.0f + expf(-gi));
    float f = 1.0f / (1.0f + expf(-gf));
    float g = tanhf(gg);
    float o = 1.0f / (1.0f + expf(-go));

    float cPrev = cellPrev[idx];
    float c = f * cPrev + i * g;
    float tanhC = tanhf(c);
    float hNew = o * tanhC;

    cellNext[idx] = c;
    hiddenNext[idx] = hNew;

    gateActivations[gateOffset + h] = i;
    gateActivations[gateOffset + hiddenSize + h] = f;
    gateActivations[gateOffset + 2 * hiddenSize + h] = g;
    gateActivations[gateOffset + 3 * hiddenSize + h] = o;
}

extern ""C"" __global__ __launch_bounds__(256) void lstm_cell_backward(
    const float* gradHidden,
    const float* gradCellNext,
    const float* gateActivations,
    const float* cellPrev,
    const float* cellNext,
    float* gradGates,
    float* gradCellPrev,
    int batchSize, int hiddenSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / hiddenSize;
    int h = idx % hiddenSize;
    int gateOffset = b * 4 * hiddenSize;

    float i = gateActivations[gateOffset + h];
    float f = gateActivations[gateOffset + hiddenSize + h];
    float g = gateActivations[gateOffset + 2 * hiddenSize + h];
    float o = gateActivations[gateOffset + 3 * hiddenSize + h];

    float cPrev = cellPrev[idx];
    float c = cellNext[idx];
    float tanhC = tanhf(c);

    float dH = gradHidden[idx];
    float dO = dH * tanhC;
    float dTanhC = dH * o;
    float dC = dTanhC * (1.0f - tanhC * tanhC);
    dC += gradCellNext[idx];

    float dF = dC * cPrev;
    float dI = dC * g;
    float dG = dC * i;
    float dCPrev = dC * f;

    float gradGi = dI * i * (1.0f - i);
    float gradGf = dF * f * (1.0f - f);
    float gradGg = dG * (1.0f - g * g);
    float gradGo = dO * o * (1.0f - o);

    gradGates[gateOffset + h] = gradGi;
    gradGates[gateOffset + hiddenSize + h] = gradGf;
    gradGates[gateOffset + 2 * hiddenSize + h] = gradGg;
    gradGates[gateOffset + 3 * hiddenSize + h] = gradGo;
    gradCellPrev[idx] = dCPrev;
}

extern ""C"" __global__ __launch_bounds__(256) void lstm_gates_precompute(
    const float* input,
    const float* hiddenPrev,
    const float* weightsIH,
    const float* weightsHH,
    const float* bias,
    float* gates,
    int batchSize, int inputSize, int hiddenSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * 4 * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / (4 * hiddenSize);
    int g = idx % (4 * hiddenSize);

    float sum = bias[g];

    for (int i = 0; i < inputSize; i++) {
        sum += weightsIH[g * inputSize + i] * input[b * inputSize + i];
    }

    for (int h = 0; h < hiddenSize; h++) {
        sum += weightsHH[g * hiddenSize + h] * hiddenPrev[b * hiddenSize + h];
    }

    gates[idx] = sum;
}

// ===========================================================================
// GRU KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void gru_cell_forward(
    const float* gatesRZ,
    const float* gateN_input,
    const float* gateN_hidden,
    const float* hiddenPrev,
    float* hiddenNext,
    float* gateActivations,
    int batchSize, int hiddenSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / hiddenSize;
    int h = idx % hiddenSize;

    float gr = gatesRZ[b * 2 * hiddenSize + h];
    float gz = gatesRZ[b * 2 * hiddenSize + hiddenSize + h];

    float r = 1.0f / (1.0f + expf(-gr));
    float z = 1.0f / (1.0f + expf(-gz));

    float nInput = gateN_input[idx];
    float nHidden = gateN_hidden[idx];
    float nPre = nInput + r * nHidden;
    float n = tanhf(nPre);

    float hPrev = hiddenPrev[idx];
    float hNew = (1.0f - z) * n + z * hPrev;

    hiddenNext[idx] = hNew;

    int actOffset = b * 3 * hiddenSize;
    gateActivations[actOffset + h] = r;
    gateActivations[actOffset + hiddenSize + h] = z;
    gateActivations[actOffset + 2 * hiddenSize + h] = n;
}

extern ""C"" __global__ __launch_bounds__(256) void gru_cell_backward(
    const float* gradHidden,
    const float* gateActivations,
    const float* hiddenPrev,
    const float* gateN_hidden,
    float* gradGatesRZ,
    float* gradGateN,
    float* gradHiddenPrev,
    int batchSize, int hiddenSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / hiddenSize;
    int h = idx % hiddenSize;

    int actOffset = b * 3 * hiddenSize;
    float r = gateActivations[actOffset + h];
    float z = gateActivations[actOffset + hiddenSize + h];
    float n = gateActivations[actOffset + 2 * hiddenSize + h];

    float hPrev = hiddenPrev[idx];
    float dH = gradHidden[idx];

    float dZ = dH * (hPrev - n);
    float dN = dH * (1.0f - z);
    float dHPrev = dH * z;

    float dNPre = dN * (1.0f - n * n);

    float nHidden = gateN_hidden[idx];
    float dR = dNPre * nHidden;
    dHPrev += dNPre * r;

    float gradGr = dR * r * (1.0f - r);
    float gradGz = dZ * z * (1.0f - z);

    gradGatesRZ[b * 2 * hiddenSize + h] = gradGr;
    gradGatesRZ[b * 2 * hiddenSize + hiddenSize + h] = gradGz;
    gradGateN[idx] = dNPre;
    gradHiddenPrev[idx] = dHPrev;
}

// ===========================================================================
// SCATTER/GATHER OPERATIONS FOR GNNs
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void scatter_add(
    const float* src,
    const int* indices,
    float* dst,
    int numElements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    int dstIdx = indices[idx];
    atomicAdd(&dst[dstIdx], src[idx]);
}

// scatter_add — bit-deterministic variant (issue #382).
// CodeRabbit (#390): one thread owns one destination cell; full sum is computed
// locally so the final write is `=`, not `+=`. Matches embedding_backward_deterministic's
// self-contained pattern — caller no longer needs to zero dst beforehand.
extern ""C"" __global__ __launch_bounds__(256) void scatter_add_deterministic(
    const float* src,
    const int* indices,
    float* dst,
    int numElements,
    int dstSize)
{
    int dstIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (dstIdx >= dstSize) return;

    float sum = 0.0f;
    for (int i = 0; i < numElements; i++) {
        if (indices[i] == dstIdx) sum += src[i];
    }
    dst[dstIdx] = sum;
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_add_batched(
    const float* src,
    const int* indices,
    float* dst,
    int numElements, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements * featureSize) return;

    int elemIdx = idx / featureSize;
    int featIdx = idx % featureSize;
    int dstIdx = indices[elemIdx];

    atomicAdd(&dst[dstIdx * featureSize + featIdx], src[idx]);
}

// CodeRabbit (#390): same self-contained-write pattern as
// scatter_add_deterministic. One thread per (dstIdx, featIdx); final `=` not `+=`.
extern ""C"" __global__ __launch_bounds__(256) void scatter_add_batched_deterministic(
    const float* src,
    const int* indices,
    float* dst,
    int numElements,
    int numNodes,
    int featureSize)
{
    int dstIdx = blockIdx.y * blockDim.y + threadIdx.y;
    int featIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (dstIdx >= numNodes || featIdx >= featureSize) return;

    float sum = 0.0f;
    for (int i = 0; i < numElements; i++) {
        if (indices[i] == dstIdx) sum += src[i * featureSize + featIdx];
    }
    dst[dstIdx * featureSize + featIdx] = sum;
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_max(
    const float* src,
    const int* indices,
    float* dst,
    int* argmax,
    int numElements, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements * featureSize) return;

    int elemIdx = idx / featureSize;
    int featIdx = idx % featureSize;
    int dstIdx = indices[elemIdx];
    int dstOffset = dstIdx * featureSize + featIdx;

    float val = src[idx];
    float old = dst[dstOffset];
    while (val > old) {
        float assumed = old;
        old = __uint_as_float(atomicCAS((unsigned int*)&dst[dstOffset], 
                        __float_as_uint(assumed),
                        __float_as_uint(val)));
        if (old == assumed) {
            if (argmax != 0) argmax[dstOffset] = elemIdx;
            break;
        }
    }
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_accumulate(
    const float* src,
    const int* indices,
    float* dst,
    int* counts,
    int numElements, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements * featureSize) return;

    int elemIdx = idx / featureSize;
    int featIdx = idx % featureSize;
    int dstIdx = indices[elemIdx];

    atomicAdd(&dst[dstIdx * featureSize + featIdx], src[idx]);

    if (featIdx == 0) {
        atomicAdd(&counts[dstIdx], 1);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_accumulate_deterministic(
    const float* src,
    const int* indices,
    float* dst,
    int* counts,
    int numElements,
    int numNodes,
    int featureSize)
{
    int dstIdx = blockIdx.y * blockDim.y + threadIdx.y;
    int featIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (dstIdx >= numNodes || featIdx >= featureSize) return;

    float sum = 0.0f;
    int cnt = 0;
    for (int i = 0; i < numElements; i++) {
        if (indices[i] == dstIdx) {
            sum += src[i * featureSize + featIdx];
            if (featIdx == 0) cnt++;
        }
    }
    dst[dstIdx * featureSize + featIdx] += sum;
    if (featIdx == 0) counts[dstIdx] += cnt;
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_normalize(
    float* dst,
    const int* counts,
    int numNodes, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numNodes * featureSize) return;

    int nodeIdx = idx / featureSize;
    int count = counts[nodeIdx];
    if (count > 0) {
        dst[idx] /= (float)count;
    }
}

// ===========================================================================
// ADDITIONAL NORMALIZATION BACKWARD KERNELS
// ===========================================================================

// Group normalization backward - Pass 1: Compute group-wise sums
// CRITICAL: Host MUST validate that C % G == 0 before launching this kernel.
// Launching with C not divisible by G will produce incorrect results.
extern ""C"" __global__ __launch_bounds__(256) void groupnorm_backward_sums(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    const float* gamma,
    float* sumDy,
    float* sumDyXhat,
    float* gradGamma,
    float* gradBeta,
    int N, int C, int H, int W, int G)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    int channelsPerGroup = C / G;
    int g = c / channelsPerGroup;

    float dy = gradOutput[idx];
    float x = input[idx];
    float m = mean[n * G + g];
    float s = invStd[n * G + g];
    float gam = gamma[c];

    float xHat = (x - m) * s;
    float dyGam = dy * gam;

    atomicAdd(&gradGamma[c], dy * xHat);
    atomicAdd(&gradBeta[c], dy);

    int groupIdx = n * G + g;
    atomicAdd(&sumDy[groupIdx], dyGam);
    atomicAdd(&sumDyXhat[groupIdx], dyGam * xHat);
}

// GroupNorm backward sums — bit-deterministic variants (issue #382).
extern ""C"" __global__ __launch_bounds__(256) void groupnorm_backward_sums_per_channel_deterministic(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    float* gradGamma,
    float* gradBeta,
    int N, int C, int H, int W, int G)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    int channelsPerGroup = C / G;
    int g = c / channelsPerGroup;
    int HW = H * W;

    float accGamma = 0.0f;
    float accBeta = 0.0f;
    for (int n = 0; n < N; n++) {
        float m = mean[n * G + g];
        float s = invStd[n * G + g];
        int baseNC = (n * C + c) * HW;
        for (int hw = 0; hw < HW; hw++) {
            float dy = gradOutput[baseNC + hw];
            float x = input[baseNC + hw];
            float xHat = (x - m) * s;
            accGamma += dy * xHat;
            accBeta += dy;
        }
    }
    // Plain assignment: each thread owns one (c) slot and performs the full
    // reduction locally. Overwriting keeps the kernel self-contained on reused
    // scratch buffers (does not require the caller to zero-init).
    gradGamma[c] = accGamma;
    gradBeta[c] = accBeta;
}

extern ""C"" __global__ __launch_bounds__(256) void groupnorm_backward_sums_per_group_deterministic(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    const float* gamma,
    float* sumDy,
    float* sumDyXhat,
    int N, int C, int H, int W, int G)
{
    int ng = blockIdx.x * blockDim.x + threadIdx.x;
    if (ng >= N * G) return;

    int n = ng / G;
    int g = ng % G;
    int channelsPerGroup = C / G;
    int cStart = g * channelsPerGroup;
    int HW = H * W;

    float m = mean[ng];
    float s = invStd[ng];

    float accDy = 0.0f;
    float accDyXhat = 0.0f;
    for (int cOff = 0; cOff < channelsPerGroup; cOff++) {
        int c = cStart + cOff;
        float gam = gamma[c];
        int baseNC = (n * C + c) * HW;
        for (int hw = 0; hw < HW; hw++) {
            float dy = gradOutput[baseNC + hw];
            float x = input[baseNC + hw];
            float xHat = (x - m) * s;
            float dyGam = dy * gam;
            accDy += dyGam;
            accDyXhat += dyGam * xHat;
        }
    }
    // Plain assignment: one thread owns each (n*G+g) slot; full reduction is
    // local. Overwriting matches the per-channel kernel and keeps the kernel
    // self-contained on reused scratch buffers.
    sumDy[ng] = accDy;
    sumDyXhat[ng] = accDyXhat;
}

// Group normalization backward - Pass 2: Compute final input gradients
extern ""C"" __global__ __launch_bounds__(256) void groupnorm_backward(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    const float* gamma,
    const float* sumDy,
    const float* sumDyXhat,
    float* gradInput,
    int N, int C, int H, int W, int G)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    int channelsPerGroup = C / G;
    int g = c / channelsPerGroup;
    int groupSize = channelsPerGroup * H * W;
    float invN = 1.0f / (float)groupSize;

    float dy = gradOutput[idx];
    float x = input[idx];
    float m = mean[n * G + g];
    float s = invStd[n * G + g];
    float gam = gamma[c];

    float xHat = (x - m) * s;
    float dyGam = dy * gam;

    int groupIdx = n * G + g;
    float sDy = sumDy[groupIdx];
    float sDyXhat = sumDyXhat[groupIdx];

    gradInput[idx] = s * (dyGam - invN * (sDy + xHat * sDyXhat));
}

// Instance normalization backward - Pass 1: Compute instance-wise sums
extern ""C"" __global__ __launch_bounds__(256) void instancenorm_backward_sums(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    const float* gamma,
    float* sumDy,
    float* sumDyXhat,
    float* gradGamma,
    float* gradBeta,
    int N, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    float dy = gradOutput[idx];
    float x = input[idx];
    float m = mean[n * C + c];
    float s = invStd[n * C + c];
    float gam = gamma[c];

    float xHat = (x - m) * s;
    float dyGam = dy * gam;

    atomicAdd(&gradGamma[c], dy * xHat);
    atomicAdd(&gradBeta[c], dy);

    int instanceIdx = n * C + c;
    atomicAdd(&sumDy[instanceIdx], dyGam);
    atomicAdd(&sumDyXhat[instanceIdx], dyGam * xHat);
}

// InstanceNorm backward sums — bit-deterministic variants (issue #382).
extern ""C"" __global__ __launch_bounds__(256) void instancenorm_backward_sums_per_channel_deterministic(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    float* gradGamma,
    float* gradBeta,
    int N, int C, int H, int W)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    int HW = H * W;
    float accGamma = 0.0f;
    float accBeta = 0.0f;
    for (int n = 0; n < N; n++) {
        float m = mean[n * C + c];
        float s = invStd[n * C + c];
        int baseNC = (n * C + c) * HW;
        for (int hw = 0; hw < HW; hw++) {
            float dy = gradOutput[baseNC + hw];
            float x = input[baseNC + hw];
            float xHat = (x - m) * s;
            accGamma += dy * xHat;
            accBeta += dy;
        }
    }
    // Plain assignment: see groupnorm_backward_sums_per_channel_deterministic
    // for the rationale (one owner per c, full local reduction).
    gradGamma[c] = accGamma;
    gradBeta[c] = accBeta;
}

extern ""C"" __global__ __launch_bounds__(256) void instancenorm_backward_sums_per_instance_deterministic(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    const float* gamma,
    float* sumDy,
    float* sumDyXhat,
    int N, int C, int H, int W)
{
    int nc = blockIdx.x * blockDim.x + threadIdx.x;
    if (nc >= N * C) return;

    int n = nc / C;
    int c = nc % C;
    int HW = H * W;

    float m = mean[nc];
    float s = invStd[nc];
    float gam = gamma[c];

    float accDy = 0.0f;
    float accDyXhat = 0.0f;
    int baseNC = nc * HW;
    for (int hw = 0; hw < HW; hw++) {
        float dy = gradOutput[baseNC + hw];
        float x = input[baseNC + hw];
        float xHat = (x - m) * s;
        float dyGam = dy * gam;
        accDy += dyGam;
        accDyXhat += dyGam * xHat;
    }
    // Plain assignment: one owner per (n*C+c), full local reduction.
    sumDy[nc] = accDy;
    sumDyXhat[nc] = accDyXhat;
}

// Instance normalization backward - Pass 2: Compute final input gradients
extern ""C"" __global__ __launch_bounds__(256) void instancenorm_backward(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    const float* gamma,
    const float* sumDy,
    const float* sumDyXhat,
    float* gradInput,
    int N, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    int instanceSize = H * W;
    float invN = 1.0f / (float)instanceSize;

    float dy = gradOutput[idx];
    float x = input[idx];
    float m = mean[n * C + c];
    float s = invStd[n * C + c];
    float gam = gamma[c];

    float xHat = (x - m) * s;
    float dyGam = dy * gam;

    int instanceIdx = n * C + c;
    float sDy = sumDy[instanceIdx];
    float sDyXhat = sumDyXhat[instanceIdx];

    gradInput[idx] = s * (dyGam - invN * (sDy + xHat * sDyXhat));
}

// ===========================================================================
// CONV3D BACKWARD KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void conv3d_backward_input(
    const float* gradOutput,
    const float* kernel,
    float* gradInput,
    int N, int inC, int D, int H, int W,
    int outC, int outD, int outH, int outW,
    int kD, int kH, int kW,
    int strideD, int strideH, int strideW,
    int padD, int padH, int padW)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * inC * D * H * W;
    if (idx >= totalSize) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int d = (idx / (W * H)) % D;
    int ic = (idx / (W * H * D)) % inC;
    int n = idx / (W * H * D * inC);

    float sum = 0.0f;

    for (int oc = 0; oc < outC; oc++) {
        for (int kd = 0; kd < kD; kd++) {
            for (int kh = 0; kh < kH; kh++) {
                for (int kw = 0; kw < kW; kw++) {
                    int od = (d + padD - kd);
                    int oh = (h + padH - kh);
                    int ow = (w + padW - kw);

                    if (od % strideD == 0 && oh % strideH == 0 && ow % strideW == 0) {
                        od /= strideD;
                        oh /= strideH;
                        ow /= strideW;

                        if (od >= 0 && od < outD && oh >= 0 && oh < outH && ow >= 0 && ow < outW) {
                            int gradOutIdx = ((n * outC + oc) * outD + od) * outH * outW + oh * outW + ow;
                            int kernelIdx = ((oc * inC + ic) * kD + kd) * kH * kW + kh * kW + kw;
                            sum += gradOutput[gradOutIdx] * kernel[kernelIdx];
                        }
                    }
                }
            }
        }
    }

    gradInput[idx] = sum;
}

extern ""C"" __global__ __launch_bounds__(256) void conv3d_backward_weights(
    const float* gradOutput,
    const float* input,
    float* gradKernel,
    int N, int inC, int D, int H, int W,
    int outC, int outD, int outH, int outW,
    int kD, int kH, int kW,
    int strideD, int strideH, int strideW,
    int padD, int padH, int padW)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalKernelSize = outC * inC * kD * kH * kW;
    if (idx >= totalKernelSize) return;

    int kw = idx % kW;
    int kh = (idx / kW) % kH;
    int kd = (idx / (kW * kH)) % kD;
    int ic = (idx / (kW * kH * kD)) % inC;
    int oc = idx / (kW * kH * kD * inC);

    float sum = 0.0f;

    for (int n = 0; n < N; n++) {
        for (int od = 0; od < outD; od++) {
            for (int oh = 0; oh < outH; oh++) {
                for (int ow = 0; ow < outW; ow++) {
                    int d = od * strideD + kd - padD;
                    int h = oh * strideH + kh - padH;
                    int w = ow * strideW + kw - padW;

                    if (d >= 0 && d < D && h >= 0 && h < H && w >= 0 && w < W) {
                        int gradOutIdx = ((n * outC + oc) * outD + od) * outH * outW + oh * outW + ow;
                        int inputIdx = ((n * inC + ic) * D + d) * H * W + h * W + w;
                        sum += gradOutput[gradOutIdx] * input[inputIdx];
                    }
                }
            }
        }
    }

    gradKernel[idx] = sum;
}

// ===========================================================================
// GLOBAL POOLING BACKWARD KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void global_avgpool_backward(
    const float* gradOutput,
    float* gradInput,
    int N, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    float scale = 1.0f / (float)(H * W);
    gradInput[idx] = gradOutput[n * C + c] * scale;
}

extern ""C"" __global__ __launch_bounds__(256) void global_maxpool_backward(
    const float* gradOutput,
    const float* input,
    const int* maxIndices,
    float* gradInput,
    int N, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    int spatialIdx = h * W + w;
    int maxIdx = maxIndices[n * C + c];

    gradInput[idx] = (spatialIdx == maxIdx) ? gradOutput[n * C + c] : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void adaptive_avgpool_backward(
    const float* gradOutput,
    float* gradInput,
    int N, int C, int H, int W, int outH, int outW)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    float sum = 0.0f;

    for (int oh = 0; oh < outH; oh++) {
        int hStart = (oh * H) / outH;
        int hEnd = ((oh + 1) * H) / outH;
        if (h < hStart || h >= hEnd) continue;

        for (int ow = 0; ow < outW; ow++) {
            int wStart = (ow * W) / outW;
            int wEnd = ((ow + 1) * W) / outW;
            if (w < wStart || w >= wEnd) continue;

            int poolSize = (hEnd - hStart) * (wEnd - wStart);
            int gradOutIdx = ((n * C + c) * outH + oh) * outW + ow;
            sum += gradOutput[gradOutIdx] / (float)poolSize;
        }
    }

    gradInput[idx] = sum;
}

// ===========================================================================
// BATCHED GEMM KERNEL
// ===========================================================================

// Batched General Matrix Multiply: C[b] = alpha * A[b] * B[b] + beta * C[b]
// Uses tiled approach with shared memory for better memory access patterns
// 16 x 16 = 256 threads per block, the kernel's __launch_bounds__: a 32 x 32 tile launched 1024 threads and HIP
// rejected the launch (hipErrorLaunchFailure, which then poisoned the context for later kernels).
#define BATCHED_TILE_SIZE 16

__device__ __forceinline__ void batched_gemm_at(
    const float* A, const float* B, float* C,
    int M, int N, int K, int batchCount,
    float alpha, float beta, int gridStrideZ)
{
    // Each block handles one tile of output
    int batch = gridStrideZ;
    int row = blockIdx.y * BATCHED_TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * BATCHED_TILE_SIZE + threadIdx.x;

    if (batch >= batchCount) return;

    // Calculate batch offsets
    int aStride = M * K;
    int bStride = K * N;
    int cStride = M * N;

    const float* Abatch = A + batch * aStride;
    const float* Bbatch = B + batch * bStride;
    float* Cbatch = C + batch * cStride;

    __shared__ float As[BATCHED_TILE_SIZE][BATCHED_TILE_SIZE + 1];
    __shared__ float Bs[BATCHED_TILE_SIZE][BATCHED_TILE_SIZE + 1];

    float sum = 0.0f;

    // Loop over tiles of K dimension
    int numTiles = (K + BATCHED_TILE_SIZE - 1) / BATCHED_TILE_SIZE;
    for (int t = 0; t < numTiles; t++)
    {
        // Load tile of A into shared memory
        int aRow = row;
        int aCol = t * BATCHED_TILE_SIZE + threadIdx.x;
        if (aRow < M && aCol < K)
            As[threadIdx.y][threadIdx.x] = Abatch[aRow * K + aCol];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        // Load tile of B into shared memory
        int bRow = t * BATCHED_TILE_SIZE + threadIdx.y;
        int bCol = col;
        if (bRow < K && bCol < N)
            Bs[threadIdx.y][threadIdx.x] = Bbatch[bRow * N + bCol];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        // Compute partial dot product for this tile
        for (int k = 0; k < BATCHED_TILE_SIZE; k++)
        {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    // Write result
    if (row < M && col < N)
    {
        int outIdx = row * N + col;
        Cbatch[outIdx] = beta == 0.0f ? alpha * sum : alpha * sum + beta * Cbatch[outIdx];
    }
}
extern ""C"" __global__ __launch_bounds__(256) void batched_gemm(
    const float* A, const float* B, float* C,
    int M, int N, int K, int batchCount,
    float alpha, float beta)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batchCount; gridStrideZ += gridDim.z)
        {
            batched_gemm_at(A, B, C, M, N, K, batchCount, alpha, beta, gridStrideZ);
            // Shared memory is reused by the next index; no thread may overwrite it while another still reads it.
            __syncthreads();
        }
}

#undef BATCHED_TILE_SIZE
"u8);
    }

    public static string[] GetKernelNames()
    {
        return new[]
        {
            "relu_backward", "sigmoid_backward", "tanh_backward", "gelu_backward",
            "softmax_backward", "leaky_relu", "leaky_relu_backward",
            "elu", "elu_backward", "silu", "swish_backward", "mish", "hardswish",
            "cross_entropy_loss", "cross_entropy_backward", "bce_loss", "bce_backward",
            "mse_loss_elementwise", "mse_backward", "smooth_l1_loss", "smooth_l1_backward",
            "triplet_loss", "triplet_loss_backward",
            // Additional loss functions
            "huber_loss_elementwise", "huber_loss", "huber_gradient", "focal_loss", "focal_gradient",
            "variance_axis_rows", "std_axis_rows",
            "mae_loss", "mae_gradient", "log_cosh_loss", "log_cosh_gradient",
            "quantile_loss", "quantile_gradient", "hinge_loss", "hinge_gradient",
            "squared_hinge_loss", "squared_hinge_gradient", "poisson_loss", "poisson_gradient",
            "exponential_loss", "exponential_gradient", "modified_huber_loss", "modified_huber_gradient",
            "categorical_cross_entropy_loss", "categorical_cross_entropy_gradient",
            "charbonnier_loss", "charbonnier_gradient", "elastic_net_loss", "elastic_net_gradient",
            "contrastive_loss", "contrastive_loss_backward",
            "clamp", "l2_norm_squared", "scale", "copy_buffer", "fill_buffer",
            "greater_than", "less_than", "equals", "where_cond",
            "compute_mean_var", "max_axis", "argmax_axis", "argmin_axis", "arg_extreme_axis_rows",
            "sgd_step", "adam_step", "adamw_step", "rmsprop_step", "adagrad_step", "nag_step", "lars_step", "lamb_step",
            "sgd_update", "adadelta_update", "amsgrad_update", "adamax_update", "lion_update", "nadam_update", "ftrl_update",
            "proximal_gradient_step", "conjugate_gradient_step",
            // L-BFGS two-loop recursion kernels
            "lbfgs_copy_vector", "lbfgs_dot_product_reduce", "lbfgs_reduce_partials", "lbfgs_axpy",
            "lbfgs_scale_vector", "lbfgs_apply_direction", "lbfgs_compute_rho", "lbfgs_update_history",
            "bfgs_step", "levenberg_marquardt_step", "trust_region_step", "admm_step", "newton_method_step", "dfp_step", "coordinate_descent_step",
            "dropout_dotnet_random_serial", "dropout_forward", "dropout_backward", "embedding_forward", "embedding_backward",
            "embedding_backward_deterministic",
            "transpose_2d", "batched_transpose", "permute_general", "rect_slice_nd", "multi_tensor_scale_by_device_scalar",
            // LSTM kernels
            "lstm_cell_forward", "lstm_cell_backward", "lstm_gates_precompute",
            // GRU kernels
            "gru_cell_forward", "gru_cell_backward",
            // Scatter/Gather for GNNs (issue #382 deterministic variants)
            "scatter_add", "scatter_add_deterministic",
            "scatter_add_batched", "scatter_add_batched_deterministic",
            "scatter_max",
            "scatter_mean_accumulate", "scatter_mean_accumulate_deterministic",
            "scatter_mean_normalize",
            // Additional normalization backward
            "groupnorm_backward_sums",
            "groupnorm_backward_sums_per_channel_deterministic",
            "groupnorm_backward_sums_per_group_deterministic",
            "groupnorm_backward",
            "instancenorm_backward_sums",
            "instancenorm_backward_sums_per_channel_deterministic",
            "instancenorm_backward_sums_per_instance_deterministic",
            "instancenorm_backward",
            // Conv3D backward
            "conv3d_backward_input", "conv3d_backward_weights",
            // Global pooling backward
            "global_avgpool_backward", "global_maxpool_backward", "adaptive_avgpool_backward",
            // Batched GEMM
            "batched_gemm"
        };
    }
}
