// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CUDA convolution kernels for neural network layers.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    /// <summary>
    /// CUDA kernels for convolution operations.
    /// </summary>
    internal static class CudaConvolutionKernels
    {
        public static string GetSource()
        {
            return KernelSourceResources.Read("CudaConvolution.main.c") + ConvEngineCore + KernelSourceResources.Read("CudaConvolution.tail.c") + Depthwise3x3SmemSource;
        }

        private const string Depthwise3x3SmemSource = @"
// PERF-164: Shared-memory 2D halo-tiled 3x3 stride=1 pad=1 depthwise conv2d.
// 32x8 thread block computes a 32x8 output tile with a 34x10 shared-memory halo tile.
// Coalesced 128-byte warp loads/stores and register-cached 3x3 weights.
extern ""C"" __global__ __launch_bounds__(256) void depthwise_conv2d_3x3_s1p1_smem(
    const float* __restrict__ input,
    const float* __restrict__ kernel,
    float* __restrict__ output,
    int batch, int channels, int height, int width)
{
    __shared__ float smem[10][34];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 32 + tx;
    const int baseX = blockIdx.x * 32;
    const int baseY = blockIdx.y * 8;
    const int hw = height * width;
    const int totalPlanes = batch * channels;

    for (int bc = blockIdx.z; bc < totalPlanes; bc += gridDim.z)
    {
        const int c = bc % channels;
        const float* __restrict__ kPtr = kernel + c * 9;
        const float w0 = __ldg(&kPtr[0]);
        const float w1 = __ldg(&kPtr[1]);
        const float w2 = __ldg(&kPtr[2]);
        const float w3 = __ldg(&kPtr[3]);
        const float w4 = __ldg(&kPtr[4]);
        const float w5 = __ldg(&kPtr[5]);
        const float w6 = __ldg(&kPtr[6]);
        const float w7 = __ldg(&kPtr[7]);
        const float w8 = __ldg(&kPtr[8]);

        const float* __restrict__ inPlane = input + (long long)bc * hw;
        float* __restrict__ outPlane = output + (long long)bc * hw;

        // Cooperatively load 10x34 halo tile (340 elements across 256 threads)
        #pragma unroll
        for (int idx = tid; idx < 340; idx += 256)
        {
            int sy = idx / 34;
            int sx = idx - sy * 34;
            int iy = baseY + sy - 1;
            int ix = baseX + sx - 1;
            float val = 0.0f;
            if ((unsigned)iy < (unsigned)height && (unsigned)ix < (unsigned)width)
            {
                val = __ldg(&inPlane[iy * width + ix]);
            }
            smem[sy][sx] = val;
        }
        __syncthreads();

        const int ox = baseX + tx;
        const int oy = baseY + ty;
        if (ox < width && oy < height)
        {
            float sum = fmaf(smem[ty    ][tx], w0,
                        fmaf(smem[ty    ][tx + 1], w1,
                        fmaf(smem[ty    ][tx + 2], w2,
                        fmaf(smem[ty + 1][tx], w3,
                        fmaf(smem[ty + 1][tx + 1], w4,
                        fmaf(smem[ty + 1][tx + 2], w5,
                        fmaf(smem[ty + 2][tx], w6,
                        fmaf(smem[ty + 2][tx + 1], w7,
                             smem[ty + 2][tx + 2] * w8))))))));
            outPlane[oy * width + ox] = sum;
        }
        if (bc + gridDim.z < totalPlanes)
            __syncthreads();
    }
}
";

        /// <summary>
        /// #1325: the implicit-GEMM conv engine's shared device code (CE_BK, ce_mainloop and the forward body
        /// conv2d_fprop_ig_body with its prologue / epilogue fusion hooks), CUDA C with no extern "C" entry points.
        /// Prepend it to another NVRTC module to instantiate the engine with fused operand transforms.
        /// </summary>
        public static string ConvEngineCore => KernelSourceResources.Read("CudaConvolution.engine_core.c");

        public static string[] GetKernelNames()
        {
            return new[]
            {
                "im2col",
                "col2im",
                "nchw_to_cnhw",
                "col2im_cnhw_bias",
                "conv2d_direct",
                "conv2d_backward_input",
                "conv2d_backward_kernel",
                "depthwise_conv2d",
                "depthwise_conv2d_3x3_s1p1_smem",
                "depthwise_conv2d_3x3s1",
                "depthwise_conv2d_backward_input_3x3s1",
                "depthwise_conv2d_backward_weights_fast",
                "conv_transpose2d",
                "conv_transpose2d_backward_input",
                "conv_transpose2d_backward_kernel",
                "conv2d_tiled",
                "conv2d_winograd_f2x2_3x3",
                "conv3d_direct",
                "trilinear_interpolate",
                "trilinear_interpolate_backward",
                "conv_transpose3d",
                "conv_transpose3d_backward_input",
                "conv_transpose3d_backward_weights",
                "spiral_conv",
                "spiral_conv_backward_input",
                "spiral_conv_backward_weights",
                "depthwise_conv2d_backward_input",
                "depthwise_conv2d_backward_weights",
                "conv2d_wgrad_implicit_gemm",
                "conv2d_wgrad_splitk_reduce", "conv2d_fprop_splitk_reduce_epi", "conv2d_dgrad_phase_reduce", "conv2d_dgrad_weight_tapmajor",
                "conv2d_dgrad_implicit_gemm",
                "conv2d_dgrad_implicit_gemm_c16",
                "conv2d_dgrad_implicit_gemm_c16_phase",
                "conv2d_fprop_ig128_tap",
                "conv2d_fprop_ig128_gen",
                "conv2d_fprop_ig64_tap",
                "conv2d_fprop_ig64_gen",
                "conv2d_wgrad_ce128",
                "conv2d_wgrad_ce64",
                "conv2d_dgrad_ce128",
                "conv2d_dgrad_ce64",
                "conv2d_dgrad_ce128_phase",
                "conv2d_dgrad_ce64_phase",
                "conv2d_fprop_ig128_tap_x3",
                "conv2d_fprop_ig128_gen_x3",
                "conv2d_fprop_ig64_tap_x3",
                "conv2d_fprop_ig64_gen_x3",
                "conv2d_wgrad_ce128_x3",
                "conv2d_wgrad_ce64_x3",
                "conv2d_dgrad_ce128_x3",
                "conv2d_dgrad_ce128_phase_x3",
                "conv2d_dgrad_ce64_x3",
                "conv2d_dgrad_ce64_phase_x3",
                "conv2d_fprop_ig128_tap_tf32",
                "conv2d_fprop_ig128_gen_tf32",
                "conv2d_fprop_ig64_tap_tf32",
                "conv2d_fprop_ig64_gen_tf32",
                "conv2d_wgrad_ce128_tf32",
                "conv2d_wgrad_ce64_tf32",
                "conv2d_dgrad_ce128_tf32",
                "conv2d_dgrad_ce128_phase_tf32",
                "conv2d_dgrad_ce64_tf32",
                "conv2d_dgrad_ce64_phase_tf32"
            };
        }
    }
}
