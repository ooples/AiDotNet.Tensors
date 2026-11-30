// Typed kernels of the CUDA generic FFT module (CudaFFTGenericKernels), kept out of the user-string heap (CS8103).
// @SUFFIX@ is the element type suffix; STORE_T, aidn_ld and aidn_st are the module's.

// Narrowing and widening fused with a layout change: [batch][rows][cols] -> [batch][cols][rows] (rows = C and cols = H*W
// is NCHW -> NHWC; the reverse call is NHWC -> NCHW). A mixed-precision convolution runs channels-last, the layout
// cuDNN's 16-bit tensor-core kernels read natively, so one pass both converts and transposes instead of a conversion
// here and cuDNN's own layout pass. 32x32 tiles through shared memory (padded against bank conflicts), block 32x8,
// grid (ceil(cols/32), ceil(rows/32), batch).
extern "C" __global__ __launch_bounds__(AIDN_FFTG_THREADS_PER_BLOCK) void fftg_transpose_from_f32@SUFFIX@(
    const float* src, STORE_T* dst, int rows, int cols)
{
    __shared__ float tile[32][33];
    size_t plane = (size_t)rows * cols;
    const float* s = src + blockIdx.z * plane;
    STORE_T* d = dst + blockIdx.z * plane;
    int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    for (int i = threadIdx.y; i < 32; i += 8)
    {
        int r = r0 + i, c = c0 + threadIdx.x;
        if (r < rows && c < cols) tile[i][threadIdx.x] = s[(size_t)r * cols + c];
    }
    __syncthreads();
    for (int i = threadIdx.y; i < 32; i += 8)
    {
        int c = c0 + i, r = r0 + threadIdx.x;
        if (c < cols && r < rows) d[(size_t)c * rows + r] = aidn_st(tile[threadIdx.x][i]);
    }
}

extern "C" __global__ __launch_bounds__(AIDN_FFTG_THREADS_PER_BLOCK) void fftg_transpose_to_f32@SUFFIX@(
    const STORE_T* src, float* dst, int rows, int cols)
{
    __shared__ float tile[32][33];
    size_t plane = (size_t)rows * cols;
    const STORE_T* s = src + blockIdx.z * plane;
    float* d = dst + blockIdx.z * plane;
    int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    for (int i = threadIdx.y; i < 32; i += 8)
    {
        int r = r0 + i, c = c0 + threadIdx.x;
        if (r < rows && c < cols) tile[i][threadIdx.x] = aidn_ld(s[(size_t)r * cols + c]);
    }
    __syncthreads();
    for (int i = threadIdx.y; i < 32; i += 8)
    {
        int c = c0 + i, r = r0 + threadIdx.x;
        if (c < cols && r < rows) d[(size_t)c * rows + r] = tile[threadIdx.x][i];
    }
}

// The same two conversions for a plane one of whose sides is short (at most 16: a filter's 3x3 window against its
// channels, a 1- or 3-channel image against its pixels), where the 32x32 tiles above leave most of each block idle (a
// 512x9 filter plane used 9 of every 32 threads; #1751). Each block takes AIDN_FFTG_THREADS_PER_BLOCK positions of the
// long side, whose source (or destination) is then one contiguous run of block * short elements: it is staged through
// shared memory so both the reads and the writes are coalesced. Rows are stored at an odd stride (no bank conflicts).
// Same element mapping and the same conversion, so the result is bit-identical to the tiled kernels.
// Block AIDN_FFTG_THREADS_PER_BLOCK, grid (ceil(long/block), batch).
#define AIDN_SKINNY_MAX 16
#define AIDN_SKINNY_STRIDE(n) ((n) | 1)

extern "C" __global__ __launch_bounds__(AIDN_FFTG_THREADS_PER_BLOCK) void fftg_transpose_from_f32_skinny@SUFFIX@(
    const float* src, STORE_T* dst, int rows, int cols)
{
    __shared__ float stage[AIDN_FFTG_THREADS_PER_BLOCK * (AIDN_SKINNY_MAX + 1)];
    size_t plane = (size_t)rows * cols;
    const float* s = src + blockIdx.y * plane;
    STORE_T* d = dst + blockIdx.y * plane;
    int t0 = blockIdx.x * AIDN_FFTG_THREADS_PER_BLOCK;
    int tx = threadIdx.x;
    if (cols <= rows)
    {
        // Source rows t0.. are contiguous: stage them, then each thread writes its row's cols outputs down the columns.
        int n = min(AIDN_FFTG_THREADS_PER_BLOCK, rows - t0), stride = AIDN_SKINNY_STRIDE(cols), span = n * cols;
        const float* base = s + (size_t)t0 * cols;
        for (int i = tx; i < span; i += AIDN_FFTG_THREADS_PER_BLOCK) stage[(i / cols) * stride + i % cols] = base[i];
        __syncthreads();
        if (tx < n)
            for (int c = 0; c < cols; c++) d[(size_t)c * rows + t0 + tx] = aidn_st(stage[tx * stride + c]);
    }
    else
    {
        // Destination rows t0.. are contiguous: each thread gathers its column down the rows, then the run is written.
        int n = min(AIDN_FFTG_THREADS_PER_BLOCK, cols - t0), stride = AIDN_SKINNY_STRIDE(rows), span = n * rows;
        if (tx < n)
            for (int r = 0; r < rows; r++) stage[tx * stride + r] = s[(size_t)r * cols + t0 + tx];
        __syncthreads();
        STORE_T* base = d + (size_t)t0 * rows;
        for (int i = tx; i < span; i += AIDN_FFTG_THREADS_PER_BLOCK) base[i] = aidn_st(stage[(i / rows) * stride + i % rows]);
    }
}

extern "C" __global__ __launch_bounds__(AIDN_FFTG_THREADS_PER_BLOCK) void fftg_transpose_to_f32_skinny@SUFFIX@(
    const STORE_T* src, float* dst, int rows, int cols)
{
    __shared__ float stage[AIDN_FFTG_THREADS_PER_BLOCK * (AIDN_SKINNY_MAX + 1)];
    size_t plane = (size_t)rows * cols;
    const STORE_T* s = src + blockIdx.y * plane;
    float* d = dst + blockIdx.y * plane;
    int t0 = blockIdx.x * AIDN_FFTG_THREADS_PER_BLOCK;
    int tx = threadIdx.x;
    if (cols <= rows)
    {
        int n = min(AIDN_FFTG_THREADS_PER_BLOCK, rows - t0), stride = AIDN_SKINNY_STRIDE(cols), span = n * cols;
        const STORE_T* base = s + (size_t)t0 * cols;
        for (int i = tx; i < span; i += AIDN_FFTG_THREADS_PER_BLOCK) stage[(i / cols) * stride + i % cols] = aidn_ld(base[i]);
        __syncthreads();
        if (tx < n)
            for (int c = 0; c < cols; c++) d[(size_t)c * rows + t0 + tx] = stage[tx * stride + c];
    }
    else
    {
        int n = min(AIDN_FFTG_THREADS_PER_BLOCK, cols - t0), stride = AIDN_SKINNY_STRIDE(rows), span = n * rows;
        if (tx < n)
            for (int r = 0; r < rows; r++) stage[tx * stride + r] = aidn_ld(s[(size_t)r * cols + t0 + tx]);
        __syncthreads();
        float* base = d + (size_t)t0 * rows;
        for (int i = tx; i < span; i += AIDN_FFTG_THREADS_PER_BLOCK) base[i] = stage[(i / rows) * stride + i % rows];
    }
}

// fftg_transpose_to_f32 with the forward convolution's epilogue folded in (#1751): each widened value gets its output
// channel's bias (bias may be null) and then the activation (act 0: none, 1: ReLU with NaN propagated, as relu_nan_safe).
// rows = H*W, cols = C: dst[b][c][s] = act(float(src[b][s][c]) + bias[c]). The same float adds as the widen followed by
// conv2d_bias_add and the activation kernel, so the result is bit-identical to those three passes, in one.
extern "C" __global__ __launch_bounds__(AIDN_FFTG_THREADS_PER_BLOCK) void fftg_transpose_to_f32_bias_act@SUFFIX@(
    const STORE_T* src, float* dst, int rows, int cols, const float* bias, int act)
{
    __shared__ float tile[32][33];
    size_t plane = (size_t)rows * cols;
    const STORE_T* s = src + blockIdx.z * plane;
    float* d = dst + blockIdx.z * plane;
    int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    for (int i = threadIdx.y; i < 32; i += 8)
    {
        int r = r0 + i, c = c0 + threadIdx.x;
        if (r < rows && c < cols) tile[i][threadIdx.x] = aidn_ld(s[(size_t)r * cols + c]);
    }
    __syncthreads();
    for (int i = threadIdx.y; i < 32; i += 8)
    {
        int c = c0 + i, r = r0 + threadIdx.x;
        if (c < cols && r < rows)
        {
            float v = tile[threadIdx.x][i];
            if (bias != 0) v = __fadd_rn(v, bias[c]);
            if (act == 1)
            {
                unsigned int bits = __float_as_uint(v) & 0x7fffffffu;
                v = (bits > 0x7f800000u) ? v : (v > 0.0f ? v : 0.0f);
            }
            d[(size_t)c * rows + r] = v;
        }
    }
}

// A convolution's backward prologue in one pass (#1751): over dY of the bias and activation epilogue, rows = C and
// cols = H*W per batch plane, g = relu ? (out > 0 ? dy : 0) : dy (relu_backward's rule, out the post-activation
// output) is written in FP32 NCHW to gradPre and narrowed channels-last into dst as fftg_transpose_from_f32 does; and
// each block's 32 positions of each channel are summed in position order into
// partials[(batch * tilesX + tileX) * C + c], which sum_around_kept_finish adds in that order into the bias gradient.
// Before, the relu backward, the bias gradient's reduction and the narrowing read dY's plane three times.
// Block 32x8, grid (ceil(cols/32), ceil(rows/32), batch).
extern "C" __global__ __launch_bounds__(AIDN_FFTG_THREADS_PER_BLOCK) void fftg_act_grad_narrow_bias@SUFFIX@(
    const float* grad, const float* out, float* gradPre, STORE_T* dst, float* partials, int rows, int cols, int relu)
{
    __shared__ float tile[32][33];
    size_t plane = (size_t)rows * cols;
    size_t offset = blockIdx.z * plane;
    int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    for (int i = threadIdx.y; i < 32; i += 8)
    {
        int r = r0 + i, c = c0 + threadIdx.x;
        float g = 0.0f;
        if (r < rows && c < cols)
        {
            size_t e = offset + (size_t)r * cols + c;
            g = grad[e];
            if (relu) g = out[e] > 0.0f ? g : 0.0f;
            gradPre[e] = g;
        }
        tile[i][threadIdx.x] = g;
    }
    __syncthreads();
    if (threadIdx.y == 0)
    {
        int r = r0 + threadIdx.x;
        if (r < rows)
        {
            float t = 0.0f;
            for (int j = 0; j < 32; j++) t += tile[threadIdx.x][j];
            partials[((size_t)blockIdx.z * gridDim.x + blockIdx.x) * rows + r] = t;
        }
    }
    STORE_T* d = dst + offset;
    for (int i = threadIdx.y; i < 32; i += 8)
    {
        int c = c0 + i, r = r0 + threadIdx.x;
        if (c < cols && r < rows) d[(size_t)c * rows + r] = aidn_st(tile[threadIdx.x][i]);
    }
}

// Channels-last rows re-strided between channel counts: dst[r][c] = src[r][c] where r < srcRows and c < srcC, else 0.
// Padding a channel count to the tensor cores' multiple of 8 (zeros contribute nothing to a convolution's sums), and
// with srcC > dstC dropping the padding again. Rows past srcRows (padded filters) are zero.
extern "C" __global__ __launch_bounds__(AIDN_FFTG_THREADS_PER_BLOCK) void fftg_channel_pad@SUFFIX@(
    const STORE_T* src, STORE_T* dst, int dstRows, int srcRows, int srcC, int dstC)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dstRows * dstC) return;
    int r = idx / dstC, c = idx - r * dstC;
    dst[idx] = (r < srcRows && c < srcC) ? src[(size_t)r * srcC + c] : (STORE_T)0;
}
