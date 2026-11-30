// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Fused operation kernels for CUDA - GEMM + Bias + Activation in single pass.
// Eliminates memory round-trips for 20-50% performance gain.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    /// <summary>
    /// Fused CUDA kernels that combine multiple operations to eliminate memory round-trips.
    /// Uses shared memory tiling for optimal GPU performance.
    /// </summary>
    internal static class CudaFusedKernels
    {
        /// <summary>
        /// Gets all fused kernel sources.
        /// </summary>
        public static string GetSource()
        {
            return @"
#include <math.h>

// ===========================================================================
// GEMM TILING PARAMETERS
// 128x128 CTA tile with 8x8 register blocking per thread.
// 16x16 thread block, each thread computes 8x8 = 64 output elements.
// Shared memory: As[BK][BM] + Bs[BK][BN] = 2 * 16 * 128 * 4 = 16 KB.
// ===========================================================================
#define BM 128
#define BN 128
#define BK 16
#define TM 8
#define TN 8
#define BLOCK_DIM 16

// ===========================================================================
// COOPERATIVE TILE LOADING MACROS WITH FLOAT4 VECTORIZATION
// float4 loads collapse 4 separate 4-byte transactions into 1 x 16-byte
// transaction per thread, giving ~4x effective bandwidth utilization.
// ===========================================================================

// Load A tile [BM x BK] into shared memory (column-major layout)
// A is row-major; strides across rows, so scalar loads are best here
#define LOAD_A_TILE_SMEM(As, A, tid, bm, bk, blockDim2, blockIdxY, t, M, K) \
    for (int _i = tid; _i < bm * bk; _i += blockDim2) { \
        int _smRow = _i % bm; \
        int _smCol = _i / bm; \
        int _gRow = blockIdxY * bm + _smRow; \
        int _gCol = t * bk + _smCol; \
        As[_smCol][_smRow] = (_gRow < M && _gCol < K) ? __ldg(&A[_gRow * K + _gCol]) : 0.0f; \
    }

// Load B tile [BK x BN] into shared memory using float4 vectorized loads
// B is row-major with BN=128 consecutive columns — ideal for float4
#define LOAD_B_TILE_SMEM_FLOAT4(Bs, B, tid, bk, bn, blockDim2, blockIdxX, t, K, N) \
    { \
        const int _bn4 = bn / 4; \
        for (int _i = tid; _i < bk * _bn4; _i += blockDim2) { \
            int _smRow = _i / _bn4; \
            int _smCol4 = _i % _bn4; \
            int _gRow = t * bk + _smRow; \
            int _gCol = blockIdxX * bn + _smCol4 * 4; \
            if (_gRow < K && _gCol + 3 < N && ((_gRow * N + _gCol) % 4 == 0)) { \
                float4 _bv = __ldg((const float4*)&B[_gRow * N + _gCol]); \
                Bs[_smRow][_smCol4 * 4 + 0] = _bv.x; \
                Bs[_smRow][_smCol4 * 4 + 1] = _bv.y; \
                Bs[_smRow][_smCol4 * 4 + 2] = _bv.z; \
                Bs[_smRow][_smCol4 * 4 + 3] = _bv.w; \
            } else { \
                Bs[_smRow][_smCol4 * 4 + 0] = (_gRow < K && _gCol < N) ? __ldg(&B[_gRow * N + _gCol]) : 0.0f; \
                Bs[_smRow][_smCol4 * 4 + 1] = (_gRow < K && _gCol + 1 < N) ? __ldg(&B[_gRow * N + _gCol + 1]) : 0.0f; \
                Bs[_smRow][_smCol4 * 4 + 2] = (_gRow < K && _gCol + 2 < N) ? __ldg(&B[_gRow * N + _gCol + 2]) : 0.0f; \
                Bs[_smRow][_smCol4 * 4 + 3] = (_gRow < K && _gCol + 3 < N) ? __ldg(&B[_gRow * N + _gCol + 3]) : 0.0f; \
            } \
        } \
    }

// ===========================================================================
// FUSED KERNELS: GEMM + BIAS + ACTIVATION
// Single kernel for entire DenseLayer forward pass.
// Eliminates memory round-trips between operations.
// Uses 128x128 tiling with 8x8 register blocking for high throughput.
// ===========================================================================

// Fused GEMM + Bias + ReLU
// output = ReLU(A * B + bias)
extern ""C"" __global__ __launch_bounds__(256) void gemm_bias_relu(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_DIM + tx;
    int rowStart = blockIdx.y * BM + ty * TM;
    int colStart = blockIdx.x * BN + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int m = 0; m < TM; m++)
        #pragma unroll
        for (int n = 0; n < TN; n++)
            acc[m][n] = 0.0f;

    int numTilesK = (K + BK - 1) / BK;
    for (int t = 0; t < numTilesK; t++) {
        // Cooperative load with __ldg for A, float4 vectorized loads for B
        LOAD_A_TILE_SMEM(As, A, tid, BM, BK, BLOCK_DIM * BLOCK_DIM, blockIdx.y, t, M, K)
        LOAD_B_TILE_SMEM_FLOAT4(Bs, B, tid, BK, BN, BLOCK_DIM * BLOCK_DIM, blockIdx.x, t, K, N)
        __syncthreads();

        // Register-blocked inner product
        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
            #pragma unroll
            for (int m = 0; m < TM; m++) a[m] = As[k][ty * TM + m];
            #pragma unroll
            for (int n = 0; n < TN; n++) b[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; m++)
                #pragma unroll
                for (int n = 0; n < TN; n++)
                    acc[m][n] = fmaf(a[m], b[n], acc[m][n]);
        }
        __syncthreads();
    }

    // Write results with bias + ReLU
    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int row = rowStart + m;
        if (row >= M) continue;
        #pragma unroll
        for (int n = 0; n < TN; n++) {
            int col = colStart + n;
            if (col < N) {
                float result = acc[m][n] + bias[col];
                C[row * N + col] = fmaxf(0.0f, result);
            }
        }
    }
}

// Fused GEMM + Bias + GELU (for Transformer FFN)
// output = GELU(A * B + bias)
extern ""C"" __global__ __launch_bounds__(256) void gemm_bias_gelu(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_DIM + tx;
    int rowStart = blockIdx.y * BM + ty * TM;
    int colStart = blockIdx.x * BN + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int m = 0; m < TM; m++)
        #pragma unroll
        for (int n = 0; n < TN; n++)
            acc[m][n] = 0.0f;

    int numTilesK = (K + BK - 1) / BK;
    for (int t = 0; t < numTilesK; t++) {
        // Cooperative load with __ldg for A, float4 vectorized loads for B
        LOAD_A_TILE_SMEM(As, A, tid, BM, BK, BLOCK_DIM * BLOCK_DIM, blockIdx.y, t, M, K)
        LOAD_B_TILE_SMEM_FLOAT4(Bs, B, tid, BK, BN, BLOCK_DIM * BLOCK_DIM, blockIdx.x, t, K, N)
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
            #pragma unroll
            for (int m = 0; m < TM; m++) a[m] = As[k][ty * TM + m];
            #pragma unroll
            for (int n = 0; n < TN; n++) b[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; m++)
                #pragma unroll
                for (int n = 0; n < TN; n++)
                    acc[m][n] = fmaf(a[m], b[n], acc[m][n]);
        }
        __syncthreads();
    }

    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float COEFF = 0.044715f;
    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int row = rowStart + m;
        if (row >= M) continue;
        #pragma unroll
        for (int n = 0; n < TN; n++) {
            int col = colStart + n;
            if (col < N) {
                float x = acc[m][n] + bias[col];
                float x3 = x * x * x;
                float inner = SQRT_2_OVER_PI * (x + COEFF * x3);
                C[row * N + col] = 0.5f * x * (1.0f + tanhf(inner));
            }
        }
    }
}

// Fused GEMM + Bias + Sigmoid
// output = Sigmoid(A * B + bias)
extern ""C"" __global__ __launch_bounds__(256) void gemm_bias_sigmoid(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_DIM + tx;
    int rowStart = blockIdx.y * BM + ty * TM;
    int colStart = blockIdx.x * BN + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int m = 0; m < TM; m++)
        #pragma unroll
        for (int n = 0; n < TN; n++)
            acc[m][n] = 0.0f;

    int numTilesK = (K + BK - 1) / BK;
    for (int t = 0; t < numTilesK; t++) {
        // Cooperative load with __ldg for A, float4 vectorized loads for B
        LOAD_A_TILE_SMEM(As, A, tid, BM, BK, BLOCK_DIM * BLOCK_DIM, blockIdx.y, t, M, K)
        LOAD_B_TILE_SMEM_FLOAT4(Bs, B, tid, BK, BN, BLOCK_DIM * BLOCK_DIM, blockIdx.x, t, K, N)
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
            #pragma unroll
            for (int m = 0; m < TM; m++) a[m] = As[k][ty * TM + m];
            #pragma unroll
            for (int n = 0; n < TN; n++) b[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; m++)
                #pragma unroll
                for (int n = 0; n < TN; n++)
                    acc[m][n] = fmaf(a[m], b[n], acc[m][n]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int row = rowStart + m;
        if (row >= M) continue;
        #pragma unroll
        for (int n = 0; n < TN; n++) {
            int col = colStart + n;
            if (col < N) {
                float x = acc[m][n] + bias[col];
                C[row * N + col] = 1.0f / (1.0f + expf(-x));
            }
        }
    }
}

// Fused GEMM + Bias + Tanh
// output = Tanh(A * B + bias)
extern ""C"" __global__ __launch_bounds__(256) void gemm_bias_tanh(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_DIM + tx;
    int rowStart = blockIdx.y * BM + ty * TM;
    int colStart = blockIdx.x * BN + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int m = 0; m < TM; m++)
        #pragma unroll
        for (int n = 0; n < TN; n++)
            acc[m][n] = 0.0f;

    int numTilesK = (K + BK - 1) / BK;
    for (int t = 0; t < numTilesK; t++) {
        // Cooperative load with __ldg for A, float4 vectorized loads for B
        LOAD_A_TILE_SMEM(As, A, tid, BM, BK, BLOCK_DIM * BLOCK_DIM, blockIdx.y, t, M, K)
        LOAD_B_TILE_SMEM_FLOAT4(Bs, B, tid, BK, BN, BLOCK_DIM * BLOCK_DIM, blockIdx.x, t, K, N)
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
            #pragma unroll
            for (int m = 0; m < TM; m++) a[m] = As[k][ty * TM + m];
            #pragma unroll
            for (int n = 0; n < TN; n++) b[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; m++)
                #pragma unroll
                for (int n = 0; n < TN; n++)
                    acc[m][n] = fmaf(a[m], b[n], acc[m][n]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int row = rowStart + m;
        if (row >= M) continue;
        #pragma unroll
        for (int n = 0; n < TN; n++) {
            int col = colStart + n;
            if (col < N) {
                float x = acc[m][n] + bias[col];
                C[row * N + col] = tanhf(x);
            }
        }
    }
}

// Fused GEMM + Bias (no activation)
// output = A * B + bias
extern ""C"" __global__ __launch_bounds__(256) void gemm_bias(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_DIM + tx;
    int rowStart = blockIdx.y * BM + ty * TM;
    int colStart = blockIdx.x * BN + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int m = 0; m < TM; m++)
        #pragma unroll
        for (int n = 0; n < TN; n++)
            acc[m][n] = 0.0f;

    int numTilesK = (K + BK - 1) / BK;
    for (int t = 0; t < numTilesK; t++) {
        // Cooperative load with __ldg for A, float4 vectorized loads for B
        LOAD_A_TILE_SMEM(As, A, tid, BM, BK, BLOCK_DIM * BLOCK_DIM, blockIdx.y, t, M, K)
        LOAD_B_TILE_SMEM_FLOAT4(Bs, B, tid, BK, BN, BLOCK_DIM * BLOCK_DIM, blockIdx.x, t, K, N)
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
            #pragma unroll
            for (int m = 0; m < TM; m++) a[m] = As[k][ty * TM + m];
            #pragma unroll
            for (int n = 0; n < TN; n++) b[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; m++)
                #pragma unroll
                for (int n = 0; n < TN; n++)
                    acc[m][n] = fmaf(a[m], b[n], acc[m][n]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int row = rowStart + m;
        if (row >= M) continue;
        #pragma unroll
        for (int n = 0; n < TN; n++) {
            int col = colStart + n;
            if (col < N)
                C[row * N + col] = acc[m][n] + bias[col];
        }
    }
}

// Fused GEMM + Bias + Swish (SiLU)
// output = Swish(A * B + bias) = x * sigmoid(x)
extern ""C"" __global__ __launch_bounds__(256) void gemm_bias_swish(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_DIM + tx;
    int rowStart = blockIdx.y * BM + ty * TM;
    int colStart = blockIdx.x * BN + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int m = 0; m < TM; m++)
        #pragma unroll
        for (int n = 0; n < TN; n++)
            acc[m][n] = 0.0f;

    int numTilesK = (K + BK - 1) / BK;
    for (int t = 0; t < numTilesK; t++) {
        // Cooperative load with __ldg for A, float4 vectorized loads for B
        LOAD_A_TILE_SMEM(As, A, tid, BM, BK, BLOCK_DIM * BLOCK_DIM, blockIdx.y, t, M, K)
        LOAD_B_TILE_SMEM_FLOAT4(Bs, B, tid, BK, BN, BLOCK_DIM * BLOCK_DIM, blockIdx.x, t, K, N)
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
            #pragma unroll
            for (int m = 0; m < TM; m++) a[m] = As[k][ty * TM + m];
            #pragma unroll
            for (int n = 0; n < TN; n++) b[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; m++)
                #pragma unroll
                for (int n = 0; n < TN; n++)
                    acc[m][n] = fmaf(a[m], b[n], acc[m][n]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int row = rowStart + m;
        if (row >= M) continue;
        #pragma unroll
        for (int n = 0; n < TN; n++) {
            int col = colStart + n;
            if (col < N) {
                float x = acc[m][n] + bias[col];
                float sigmoid = 1.0f / (1.0f + expf(-x));
                C[row * N + col] = x * sigmoid;
            }
        }
    }
}

// Fused GEMM + Bias + LeakyReLU
// output = LeakyReLU(A * B + bias, alpha)
extern ""C"" __global__ __launch_bounds__(256) void gemm_bias_leaky_relu(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K, float alpha)
{
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * BLOCK_DIM + tx;
    int rowStart = blockIdx.y * BM + ty * TM;
    int colStart = blockIdx.x * BN + tx * TN;

    float acc[TM][TN];
    #pragma unroll
    for (int m = 0; m < TM; m++)
        #pragma unroll
        for (int n = 0; n < TN; n++)
            acc[m][n] = 0.0f;

    int numTilesK = (K + BK - 1) / BK;
    for (int t = 0; t < numTilesK; t++) {
        // Cooperative load with __ldg for A, float4 vectorized loads for B
        LOAD_A_TILE_SMEM(As, A, tid, BM, BK, BLOCK_DIM * BLOCK_DIM, blockIdx.y, t, M, K)
        LOAD_B_TILE_SMEM_FLOAT4(Bs, B, tid, BK, BN, BLOCK_DIM * BLOCK_DIM, blockIdx.x, t, K, N)
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
            #pragma unroll
            for (int m = 0; m < TM; m++) a[m] = As[k][ty * TM + m];
            #pragma unroll
            for (int n = 0; n < TN; n++) b[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; m++)
                #pragma unroll
                for (int n = 0; n < TN; n++)
                    acc[m][n] = fmaf(a[m], b[n], acc[m][n]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; m++) {
        int row = rowStart + m;
        if (row >= M) continue;
        #pragma unroll
        for (int n = 0; n < TN; n++) {
            int col = colStart + n;
            if (col < N) {
                float x = acc[m][n] + bias[col];
                C[row * N + col] = x >= 0.0f ? x : alpha * x;
            }
        }
    }
}

// ===========================================================================
// FUSED LAYERNORM + ACTIVATION KERNELS
// Single kernel for LayerNorm + scale/bias + activation.
// ===========================================================================

// Fused LayerNorm + ReLU
// output = ReLU(gamma * (x - mean) / sqrt(var + eps) + beta)
extern ""C"" __global__ __launch_bounds__(256) void layernorm_relu(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int batchSize, int normalizedSize, float epsilon)
{
    int batch = blockIdx.x;
    if (batch >= batchSize) return;

    extern __shared__ float smem[];
    float* sdata = smem;

    int tid = threadIdx.x;
    int baseIdx = batch * normalizedSize;

    // Compute mean using parallel reduction
    float localSum = 0.0f;
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        localSum += input[baseIdx + i];
    }
    sdata[tid] = localSum;
    __syncthreads();

    for (int s_active = blockDim.x, s = (blockDim.x + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (tid < s && tid + s < s_active) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float mean = sdata[0] / normalizedSize;
    __syncthreads();

    // Compute variance
    float localVar = 0.0f;
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        float diff = input[baseIdx + i] - mean;
        localVar += diff * diff;
    }
    sdata[tid] = localVar;
    __syncthreads();

    for (int s_active = blockDim.x, s = (blockDim.x + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (tid < s && tid + s < s_active) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float invStd = rsqrtf(sdata[0] / normalizedSize + epsilon);

    // Normalize, scale, shift, and apply ReLU
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        float normalized = (input[baseIdx + i] - mean) * invStd;
        float result = gamma[i] * normalized + beta[i];
        output[baseIdx + i] = fmaxf(0.0f, result);
    }
}

// Fused LayerNorm + GELU (critical for Transformers)
extern ""C"" __global__ __launch_bounds__(256) void layernorm_gelu(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int batchSize, int normalizedSize, float epsilon)
{
    int batch = blockIdx.x;
    if (batch >= batchSize) return;

    extern __shared__ float smem[];
    float* sdata = smem;

    int tid = threadIdx.x;
    int baseIdx = batch * normalizedSize;

    // Compute mean
    float localSum = 0.0f;
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        localSum += input[baseIdx + i];
    }
    sdata[tid] = localSum;
    __syncthreads();

    for (int s_active = blockDim.x, s = (blockDim.x + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (tid < s && tid + s < s_active) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float mean = sdata[0] / normalizedSize;
    __syncthreads();

    // Compute variance
    float localVar = 0.0f;
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        float diff = input[baseIdx + i] - mean;
        localVar += diff * diff;
    }
    sdata[tid] = localVar;
    __syncthreads();

    for (int s_active = blockDim.x, s = (blockDim.x + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (tid < s && tid + s < s_active) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float invStd = rsqrtf(sdata[0] / normalizedSize + epsilon);

    // Normalize, scale, shift, and apply GELU
    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float COEFF = 0.044715f;
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        float normalized = (input[baseIdx + i] - mean) * invStd;
        float x = gamma[i] * normalized + beta[i];
        float x3 = x * x * x;
        float inner = SQRT_2_OVER_PI * (x + COEFF * x3);
        output[baseIdx + i] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

// ===========================================================================
// FUSED RESIDUAL + LAYERNORM KERNELS (for Transformer blocks)
// ===========================================================================

// Fused Residual Add + LayerNorm
// output = LayerNorm(x + residual)
extern ""C"" __global__ __launch_bounds__(256) void residual_layernorm(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    float* __restrict__ output,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    int batchSize, int normalizedSize, float epsilon)
{
    int batch = blockIdx.x;
    if (batch >= batchSize) return;

    extern __shared__ float smem[];
    float* sdata = smem;

    int tid = threadIdx.x;
    int baseIdx = batch * normalizedSize;

    // Compute mean of (input + residual)
    float localSum = 0.0f;
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        localSum += input[baseIdx + i] + residual[baseIdx + i];
    }
    sdata[tid] = localSum;
    __syncthreads();

    for (int s_active = blockDim.x, s = (blockDim.x + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (tid < s && tid + s < s_active) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float mean = sdata[0] / normalizedSize;
    __syncthreads();

    // Compute variance
    float localVar = 0.0f;
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        float val = input[baseIdx + i] + residual[baseIdx + i];
        float diff = val - mean;
        localVar += diff * diff;
    }
    sdata[tid] = localVar;
    __syncthreads();

    for (int s_active = blockDim.x, s = (blockDim.x + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (tid < s && tid + s < s_active) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float invStd = rsqrtf(sdata[0] / normalizedSize + epsilon);

    // Normalize, scale, shift
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        float val = input[baseIdx + i] + residual[baseIdx + i];
        float normalized = (val - mean) * invStd;
        output[baseIdx + i] = gamma[i] * normalized + beta[i];
    }
}

// ===========================================================================
// FUSED SOFTMAX KERNELS (for Attention)
// ===========================================================================

// Fused Scale + Softmax (for attention: softmax(Q*K^T / sqrt(d)))
extern ""C"" __global__ __launch_bounds__(256) void scaled_softmax(
    const float* __restrict__ input,
    float* __restrict__ output,
    int batchSize, int seqLen, float scale)
{
    int batch = blockIdx.x;
    if (batch >= batchSize) return;

    extern __shared__ float smem[];

    int tid = threadIdx.x;
    int baseIdx = batch * seqLen;

    // Find max for numerical stability
    float localMax = -INFINITY;
    for (int i = tid; i < seqLen; i += blockDim.x) {
        float val = input[baseIdx + i] * scale;
        if (val > localMax) localMax = val;
    }
    smem[tid] = localMax;
    __syncthreads();

    for (int s_active = blockDim.x, s = (blockDim.x + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (tid < s && tid + s < s_active) {
            if (smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        }
        __syncthreads();
    }
    float maxVal = smem[0];
    __syncthreads();

    // Compute sum of exp
    float localSum = 0.0f;
    for (int i = tid; i < seqLen; i += blockDim.x) {
        float val = input[baseIdx + i] * scale;
        localSum += expf(val - maxVal);
    }
    smem[tid] = localSum;
    __syncthreads();

    for (int s_active = blockDim.x, s = (blockDim.x + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (tid < s && tid + s < s_active) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float sumExp = smem[0];
    float invSum = 1.0f / sumExp;

    // Compute softmax
    for (int i = tid; i < seqLen; i += blockDim.x) {
        float val = input[baseIdx + i] * scale;
        output[baseIdx + i] = expf(val - maxVal) * invSum;
    }
}

// ===========================================================================
// FUSED BIAS + DROPOUT KERNELS
// ===========================================================================

// Fused Bias + Dropout (for training)
__device__ __forceinline__ void bias_dropout_at(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ bias,
    const unsigned int* __restrict__ mask,
    int rows, int cols, float dropoutProb, float scale, int gridStrideY)
{
    // 2D grid: gridStrideY = row, blockIdx.x * blockDim.x + threadIdx.x = column
    // Eliminates ~20-cycle integer division from idx % cols
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = gridStrideY;
    if (col >= cols || row >= rows) return;

    int idx = row * cols + col;
    float val = input[idx] + __ldg(&bias[col]);

    // Apply dropout using pre-generated mask
    unsigned int m = __ldg(&mask[idx]);
    output[idx] = (m != 0) ? val * scale : 0.0f;
}
extern ""C"" __global__ __launch_bounds__(256) void bias_dropout(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ bias,
    const unsigned int* __restrict__ mask,
    int rows, int cols, float dropoutProb, float scale)
{
    // gridDim.y is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideY = blockIdx.y; gridStrideY < rows; gridStrideY += gridDim.y)
        bias_dropout_at(input, output, bias, mask, rows, cols, dropoutProb, scale, gridStrideY);
}

// ===========================================================================
// FUSED BATCHNORM + ACTIVATION KERNELS (INFERENCE MODE)
// ===========================================================================

// Fused BatchNorm + ReLU (Inference)
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_relu(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ runningMean,
    const float* __restrict__ runningVar,
    int batch, int channels, int spatialSize, float epsilon)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batch * channels * spatialSize;
    if (idx >= totalSize) return;

    int c = (idx / spatialSize) % channels;
    float mean = runningMean[c];
    float var = runningVar[c];
    float invStd = rsqrtf(var + epsilon);
    float g = gamma[c];
    float b = beta[c];

    float normalized = (input[idx] - mean) * invStd;
    float result = g * normalized + b;
    output[idx] = (__float_as_int(result) & 0x7fffffff) > 0x7f800000 ? result : fmaxf(0.0f, result);
}

// Fused BatchNorm + GELU (Inference)
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_gelu(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ runningMean,
    const float* __restrict__ runningVar,
    int batch, int channels, int spatialSize, float epsilon)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batch * channels * spatialSize;
    if (idx >= totalSize) return;

    int c = (idx / spatialSize) % channels;
    float mean = runningMean[c];
    float var = runningVar[c];
    float invStd = rsqrtf(var + epsilon);
    float g = gamma[c];
    float b = beta[c];

    float normalized = (input[idx] - mean) * invStd;
    float x = g * normalized + b;

    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float COEFF = 0.044715f;
    float x3 = x * x * x;
    float inner = SQRT_2_OVER_PI * (x + COEFF * x3);
    output[idx] = 0.5f * x * (1.0f + tanhf(inner));
}

// Fused BatchNorm + Sigmoid (Inference)
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_sigmoid(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ runningMean,
    const float* __restrict__ runningVar,
    int batch, int channels, int spatialSize, float epsilon)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batch * channels * spatialSize;
    if (idx >= totalSize) return;

    int c = (idx / spatialSize) % channels;
    float mean = runningMean[c];
    float var = runningVar[c];
    float invStd = rsqrtf(var + epsilon);
    float g = gamma[c];
    float b = beta[c];

    float normalized = (input[idx] - mean) * invStd;
    float x = g * normalized + b;
    output[idx] = 1.0f / (1.0f + expf(-x));
}

// Fused BatchNorm + Tanh (Inference)
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_tanh(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ runningMean,
    const float* __restrict__ runningVar,
    int batch, int channels, int spatialSize, float epsilon)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batch * channels * spatialSize;
    if (idx >= totalSize) return;

    int c = (idx / spatialSize) % channels;
    float mean = runningMean[c];
    float var = runningVar[c];
    float invStd = rsqrtf(var + epsilon);
    float g = gamma[c];
    float b = beta[c];

    float normalized = (input[idx] - mean) * invStd;
    float x = g * normalized + b;
    output[idx] = tanhf(x);
}

// Fused BatchNorm + ReLU6 (Inference): MobileNetV2's depthwise stage, whose batch norm cannot fold into the
// convolution before it. Without it the activation ran on the host (a download, a scalar loop and an upload per call).
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_relu6(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ runningMean,
    const float* __restrict__ runningVar,
    int batch, int channels, int spatialSize, float epsilon)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batch * channels * spatialSize;
    if (idx >= totalSize) return;

    int c = (idx / spatialSize) % channels;
    float invStd = rsqrtf(runningVar[c] + epsilon);
    float x = gamma[c] * ((input[idx] - runningMean[c]) * invStd) + beta[c];
    output[idx] = fminf(fmaxf(x, 0.0f), 6.0f);
}

// Fused Residual + BatchNorm + ReLU
extern ""C"" __global__ __launch_bounds__(256) void residual_batchnorm_relu(
    const float* __restrict__ input,
    const float* __restrict__ residual,
    float* __restrict__ output,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ runningMean,
    const float* __restrict__ runningVar,
    int batch, int channels, int spatialSize, float epsilon)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batch * channels * spatialSize;
    if (idx >= totalSize) return;

    int c = (idx / spatialSize) % channels;
    float mean = runningMean[c];
    float var = runningVar[c];
    float invStd = rsqrtf(var + epsilon);
    float g = gamma[c];
    float b = beta[c];

    float normalized = (input[idx] - mean) * invStd;
    float result = g * normalized + b + residual[idx];
    output[idx] = (__float_as_int(result) & 0x7fffffff) > 0x7f800000 ? result : fmaxf(0.0f, result);
}

// ===========================================================================
// FUSED ELEMENT-WISE KERNELS
// Single-pass operations that eliminate intermediate allocations
// ===========================================================================

// Fused linear interpolation: output = (1-t)*a + t*b = a + t*(b-a)
// Uses fused multiply-add (fmaf) for maximum precision and throughput
extern ""C"" __global__ __launch_bounds__(256) void lerp_fused(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ output,
    float t,
    int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // fmaf(t, b[idx] - a[idx], a[idx]) = a[idx] + t * (b[idx] - a[idx])
    output[idx] = fmaf(t, b[idx] - a[idx], a[idx]);
}

// Fused scaled addition: output = scaleA * a + scaleB * b
// Common in diffusion models: alpha * signal + sigma * noise
// Uses fmaf for precision: fmaf(scaleA, a, scaleB * b)
extern ""C"" __global__ __launch_bounds__(256) void add_scaled(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ output,
    float scaleA,
    float scaleB,
    int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = fmaf(scaleA, a[idx], scaleB * b[idx]);
}

// ===========================================================================
// REDUCTION KERNELS
// ===========================================================================

// Two-pass variance reduction using shared memory
// Pass 1: compute mean, Pass 2: compute variance
// This kernel computes the mean using parallel reduction
extern ""C"" __global__ __launch_bounds__(256) void reduce_mean_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int size)
{
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load and accumulate
    float sum = 0.0f;
    for (int i = idx; i < size; i += blockDim.x * gridDim.x) {
        sum += input[i];
    }

    // Warp-level reduction first (no __syncthreads needed within a warp)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);

    // Write warp results to shared memory
    int lane = tid & 31;
    int warpId = tid >> 5;
    if (lane == 0) sdata[warpId] = sum;
    __syncthreads();

    // Final reduction across warps (only first warp)
    int numWarps = (blockDim.x + 31) >> 5;
    if (tid < numWarps) {
        sum = sdata[tid];
        unsigned int warp_mask = (numWarps >= 32) ? 0xFFFFFFFF : ((1u << numWarps) - 1);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(warp_mask, sum, offset);
        // NON-DETERMINISTIC (issue #382); see reduce_mean_kernel_deterministic.
        if (tid == 0)
            atomicAdd(output, sum);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_mean_kernel_deterministic(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    extern __shared__ float sdata_dm[];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < size; i += blockDim.x) sum += input[i];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    int lane = tid & 31;
    int warpId = tid >> 5;
    if (lane == 0) sdata_dm[warpId] = sum;
    __syncthreads();
    int numWarps = (blockDim.x + 31) >> 5;
    if (tid < numWarps) {
        sum = sdata_dm[tid];
        unsigned int warp_mask = (numWarps >= 32) ? 0xFFFFFFFF : ((1u << numWarps) - 1);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(warp_mask, sum, offset);
        // Write the raw sum (matching the non-deterministic kernel above which
        // writes a sum via atomicAdd). The caller does the /size normalization
        // post-kernel; dividing here as well would mean deterministic mode
        // normalizes twice and returns a value `size`x smaller than the
        // non-deterministic path (CodeRabbit PR #390).
        if (tid == 0) *output = sum;
    }
}

// Compute variance given a known mean, using parallel reduction
extern ""C"" __global__ __launch_bounds__(256) void reduce_variance_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    float mean,
    int size)
{
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load and accumulate squared differences
    float sum = 0.0f;
    for (int i = idx; i < size; i += blockDim.x * gridDim.x) {
        float diff = input[i] - mean;
        sum += diff * diff;
    }

    // Warp-level reduction first
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);

    // Write warp results to shared memory
    int lane = tid & 31;
    int warpId = tid >> 5;
    if (lane == 0) sdata[warpId] = sum;
    __syncthreads();

    // Final reduction across warps (only first warp)
    int numWarps2 = (blockDim.x + 31) >> 5;
    if (tid < numWarps2) {
        sum = sdata[tid];
        unsigned int warp_mask2 = (numWarps2 >= 32) ? 0xFFFFFFFF : ((1u << numWarps2) - 1);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(warp_mask2, sum, offset);
        // NON-DETERMINISTIC (issue #382); see reduce_variance_kernel_deterministic.
        if (tid == 0)
            atomicAdd(output, sum);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_variance_kernel_deterministic(
    const float* __restrict__ input, float* __restrict__ output, float mean, int size)
{
    extern __shared__ float sdata_dv[];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < size; i += blockDim.x) {
        float diff = input[i] - mean;
        sum += diff * diff;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    int lane = tid & 31;
    int warpId = tid >> 5;
    if (lane == 0) sdata_dv[warpId] = sum;
    __syncthreads();
    int numWarps = (blockDim.x + 31) >> 5;
    if (tid < numWarps) {
        sum = sdata_dv[tid];
        unsigned int warp_mask = (numWarps >= 32) ? 0xFFFFFFFF : ((1u << numWarps) - 1);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(warp_mask, sum, offset);
        if (tid == 0) *output = sum;
    }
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
                "gemm_bias_relu",
                "gemm_bias_gelu",
                "gemm_bias_sigmoid",
                "gemm_bias_tanh",
                "gemm_bias",
                "gemm_bias_swish",
                "gemm_bias_leaky_relu",
                "layernorm_relu",
                "layernorm_gelu",
                "residual_layernorm",
                "scaled_softmax",
                "bias_dropout",
                "batchnorm_relu",
                "batchnorm_gelu",
                "batchnorm_sigmoid",
                "batchnorm_tanh",
                "batchnorm_relu6",
                "residual_batchnorm_relu",
                "lerp_fused",
                "add_scaled",
                "reduce_mean_kernel",
                "reduce_mean_kernel_deterministic",
                "reduce_variance_kernel",
                "reduce_variance_kernel_deterministic"
            };
        }
    }
}
