using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Winograd convolution for 3x3 kernels with stride=1.
/// Reduces multiplications by 2.25x (36 muls per 4 outputs → 16 muls).
/// Based on F(2x2, 3x3) Winograd algorithm.
/// </summary>
internal static class WinogradHelper
{
    // Winograd F(2,3) transform matrices
    // G: kernel transform (4x3)
    // B: input transform (4x4)
    // A: output transform (2x4)
    private static readonly float[] G =
    {
        1f, 0f, 0f,
        0.5f, 0.5f, 0.5f,
        0.5f, -0.5f, 0.5f,
        0f, 0f, 1f
    };

    private static readonly float[] Gt =
    {
        1f, 0.5f, 0.5f, 0f,
        0f, 0.5f, -0.5f, 0f,
        0f, 0.5f, 0.5f, 1f
    };

    private static readonly float[] B =
    {
        1f, 0f, -1f, 0f,
        0f, 1f, 1f, 0f,
        0f, -1f, 1f, 0f,
        0f, 1f, 0f, -1f
    };

    private static readonly float[] Bt =
    {
        1f, 0f, 0f, 0f,
        0f, 1f, -1f, 1f,
        -1f, 1f, 1f, 0f,
        0f, 0f, 0f, -1f
    };

    private static readonly float[] At =
    {
        1f, 1f, 1f, 0f,
        0f, 1f, -1f, -1f
    };

    private static readonly float[] A =
    {
        1f, 0f,
        1f, 1f,
        1f, -1f,
        0f, -1f
    };

    // Minimum output dimension for Winograd to be beneficial
    // Below this, im2col+GEMM is faster due to single large GEMM vs 16 small ones
    private const int MinOutputDimForWinograd = 224;

    /// <summary>
    /// Check if Winograd can be used for this convolution.
    /// Winograd is only beneficial for 3x3 kernels with stride=1, dilation=1,
    /// and when output is large enough that the overhead is amortized.
    /// </summary>
    public static bool CanUseWinograd(int kernelH, int kernelW, int strideH, int strideW, int dilationH, int dilationW)
    {
        // Winograd F(2,3) only works for 3x3 kernels with stride=1, dilation=1
        // and is only beneficial for larger outputs (overhead of 16 GEMMs vs 1 large GEMM)
        return kernelH == 3 && kernelW == 3 &&
               strideH == 1 && strideW == 1 &&
               dilationH == 1 && dilationW == 1;
    }

    /// <summary>
    /// Check if Winograd should be used for this convolution, considering output size.
    /// </summary>
    public static bool ShouldUseWinograd(int kernelH, int kernelW, int strideH, int strideW, int dilationH, int dilationW, int outputH, int outputW)
    {
        if (!CanUseWinograd(kernelH, kernelW, strideH, strideW, dilationH, dilationW))
        {
            return false;
        }

        // Only use Winograd when output is large enough to amortize the overhead
        // 16 small GEMMs have significant overhead compared to 1 large GEMM
        return outputH >= MinOutputDimForWinograd && outputW >= MinOutputDimForWinograd;
    }

    /// <summary>
    /// Performs 3x3 convolution using Winograd F(2,3) algorithm.
    /// Output size must be valid for 2x2 output tiles.
    /// </summary>
    public static void Conv2DWinograd(
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> kernel,
        Span<float> output,
        int batch,
        int inChannels,
        int height,
        int width,
        int outChannels,
        int padH,
        int padW)
    {
        // Output dimensions (assumes stride=1)
        int outputH = height + 2 * padH - 2;
        int outputW = width + 2 * padW - 2;

        // Number of 2x2 tiles in output
        int tilesH = (outputH + 1) / 2;
        int tilesW = (outputW + 1) / 2;
        int numTiles = tilesH * tilesW;

        var pool = ArrayPool<float>.Shared;

        // Allocate workspace
        // Transformed kernels: [outChannels, inChannels, 4, 4]
        float[] transformedKernels = pool.Rent(outChannels * inChannels * 16);
        // Transformed input tiles: [inChannels, 16, numTiles]
        float[] transformedInput = pool.Rent(inChannels * 16 * numTiles);
        // Elementwise product result: [outChannels, 16, numTiles]
        float[] transformedOutput = pool.Rent(outChannels * 16 * numTiles);

        try
        {
            // Step 1: Transform all kernels
            TransformKernels(kernel, transformedKernels, outChannels, inChannels);

            // Process each batch element
            for (int b = 0; b < batch; b++)
            {
                int inputOffset = b * inChannels * height * width;
                int outputOffset = b * outChannels * outputH * outputW;

                // Step 2: Transform input tiles
                TransformInput(
                    input.Slice(inputOffset, inChannels * height * width),
                    transformedInput,
                    inChannels, height, width, padH, padW, tilesH, tilesW);

                // Step 3: Batched element-wise multiply and accumulate
                // For each Winograd element (0-15), do GEMM across tiles
                ComputeWinogradGemm(
                    transformedKernels, transformedInput, transformedOutput,
                    outChannels, inChannels, numTiles);

                // Step 4: Transform output tiles back to spatial domain
                TransformOutput(
                    transformedOutput,
                    output.Slice(outputOffset, outChannels * outputH * outputW),
                    outChannels, outputH, outputW, tilesH, tilesW);
            }
        }
        finally
        {
            pool.Return(transformedKernels);
            pool.Return(transformedInput);
            pool.Return(transformedOutput);
        }
    }

    /// <summary>
    /// Transform 3x3 kernels to 4x4 Winograd domain: U = G @ g @ G^T
    /// Layout: [element][outChannels][inChannels] for GEMM-friendly access
    /// </summary>
    private static void TransformKernels(
        ReadOnlySpan<float> kernels,
        Span<float> transformed,
        int outChannels,
        int inChannels)
    {
        Span<float> temp = stackalloc float[12]; // 4x3 intermediate
        int ocIcSize = outChannels * inChannels;

        for (int oc = 0; oc < outChannels; oc++)
        {
            for (int ic = 0; ic < inChannels; ic++)
            {
                int srcOffset = (oc * inChannels + ic) * 9;
                // Closed-form U = G @ g @ G^T without dense 4x3x3 / 4x3x4 matrix multiplies.
                for (int j = 0; j < 3; j++)
                {
                    float g0 = kernels[srcOffset + j];
                    float g1 = kernels[srcOffset + 3 + j];
                    float g2 = kernels[srcOffset + 6 + j];
                    float g02 = g0 + g2;
                    temp[j] = g0;
                    temp[3 + j] = 0.5f * (g02 + g1);
                    temp[6 + j] = 0.5f * (g02 - g1);
                    temp[9 + j] = g2;
                }

                int baseCell = oc * inChannels + ic;
                for (int i = 0; i < 4; i++)
                {
                    float t0 = temp[i * 3];
                    float t1 = temp[i * 3 + 1];
                    float t2 = temp[i * 3 + 2];
                    float t02 = t0 + t2;
                    int rowElem = i * 4;
                    transformed[rowElem * ocIcSize + baseCell] = t0;
                    transformed[(rowElem + 1) * ocIcSize + baseCell] = 0.5f * (t02 + t1);
                    transformed[(rowElem + 2) * ocIcSize + baseCell] = 0.5f * (t02 - t1);
                    transformed[(rowElem + 3) * ocIcSize + baseCell] = t2;
                }
            }
        }
    }

    /// <summary>
    /// Transform 4x4 input tiles to Winograd domain: V = B^T @ d @ B
    /// Layout: [element][channels][numTiles] for GEMM-friendly access
    /// </summary>
    private static void TransformInput(
        ReadOnlySpan<float> input,
        Span<float> transformed,
        int channels,
        int height,
        int width,
        int padH,
        int padW,
        int tilesH,
        int tilesW)
    {
        int numTiles = tilesH * tilesW;
        int channelTileSize = channels * numTiles;
        Span<float> d = stackalloc float[16];
        Span<float> t = stackalloc float[16];

        for (int c = 0; c < channels; c++)
        {
            int channelOffset = c * height * width;
            int cBase = c * numTiles;

            for (int th = 0; th < tilesH; th++)
            {
                int startH = th * 2 - padH;
                bool interiorH = startH >= 0 && startH + 4 <= height;

                for (int tw = 0; tw < tilesW; tw++)
                {
                    int tileIdx = th * tilesW + tw;
                    int startW = tw * 2 - padW;

                    if (interiorH && startW >= 0 && startW + 4 <= width)
                    {
                        int r0 = channelOffset + startH * width + startW;
                        int r1 = r0 + width, r2 = r1 + width, r3 = r2 + width;
                        d[0] = input[r0]; d[1] = input[r0 + 1]; d[2] = input[r0 + 2]; d[3] = input[r0 + 3];
                        d[4] = input[r1]; d[5] = input[r1 + 1]; d[6] = input[r1 + 2]; d[7] = input[r1 + 3];
                        d[8] = input[r2]; d[9] = input[r2 + 1]; d[10] = input[r2 + 2]; d[11] = input[r2 + 3];
                        d[12] = input[r3]; d[13] = input[r3 + 1]; d[14] = input[r3 + 2]; d[15] = input[r3 + 3];
                    }
                    else
                    {
                        ExtractTile(input, channelOffset, height, width, startH, startW, d);
                    }

                    // Closed-form temp = B^T @ d (Lavin & Gray F(2,3) transform, zero multiplies)
                    for (int j = 0; j < 4; j++)
                    {
                        float d0 = d[j], d1 = d[4 + j], d2 = d[8 + j], d3 = d[12 + j];
                        t[j] = d0 - d2;
                        t[4 + j] = d1 + d2;
                        t[8 + j] = -d1 + d2;
                        t[12 + j] = d1 - d3;
                    }

                    // Closed-form result = temp @ B (zero multiplies), written directly to [elem][c][tileIdx]
                    int cell = cBase + tileIdx;
                    for (int i = 0; i < 4; i++)
                    {
                        float t0 = t[i * 4], t1 = t[i * 4 + 1], t2 = t[i * 4 + 2], t3 = t[i * 4 + 3];
                        int rowElem = i * 4;
                        transformed[rowElem * channelTileSize + cell] = t0 - t2;
                        transformed[(rowElem + 1) * channelTileSize + cell] = t1 + t2;
                        transformed[(rowElem + 2) * channelTileSize + cell] = -t1 + t2;
                        transformed[(rowElem + 3) * channelTileSize + cell] = t1 - t3;
                    }
                }
            }
        }
    }

    /// <summary>
    /// Compute Winograd GEMM: For each Winograd element, perform batched GEMM.
    /// Uses BLAS GEMM for each of the 16 Winograd elements.
    /// Layout: kernels[elem][oc][ic], input[elem][ic][tile], output[elem][oc][tile]
    /// </summary>
    private static void ComputeWinogradGemm(
        ReadOnlySpan<float> transformedKernels,
        ReadOnlySpan<float> transformedInput,
        Span<float> transformedOutput,
        int outChannels,
        int inChannels,
        int numTiles)
    {
        // Clear output
        transformedOutput.Clear();

        int ocIcSize = outChannels * inChannels;
        int icTileSize = inChannels * numTiles;
        int ocTileSize = outChannels * numTiles;

        // For each Winograd element (0-15), perform GEMM:
        // C[elem] = A[elem] @ B[elem]
        // where A is [outChannels x inChannels], B is [inChannels x numTiles]
        for (int elem = 0; elem < 16; elem++)
        {
            int kernelOffset = elem * ocIcSize;
            int inputOffset = elem * icTileSize;
            int outputOffset = elem * ocTileSize;

            // Try BLAS GEMM first for this element
            BlasProvider.Gemm(
                outChannels, numTiles, inChannels,
                transformedKernels.Slice(kernelOffset, ocIcSize),
                inChannels,
                transformedInput.Slice(inputOffset, icTileSize),
                numTiles,
                transformedOutput.Slice(outputOffset, ocTileSize),
                numTiles);
        }
    }

    /// <summary>
    /// Transform Winograd output back to spatial domain: Y = A^T @ M @ A
    /// Layout: input is [element][outChannels][numTiles]
    /// </summary>
    private static void TransformOutput(
        ReadOnlySpan<float> transformed,
        Span<float> output,
        int outChannels,
        int outputH,
        int outputW,
        int tilesH,
        int tilesW)
    {
        int numTiles = tilesH * tilesW;
        int ocTileSize = outChannels * numTiles;
        Span<float> m = stackalloc float[16];

        for (int oc = 0; oc < outChannels; oc++)
        {
            int ocBase = oc * numTiles;
            int channelOffset = oc * outputH * outputW;

            for (int th = 0; th < tilesH; th++)
            {
                int outH = th * 2;
                bool fullH = outH + 1 < outputH;

                for (int tw = 0; tw < tilesW; tw++)
                {
                    int tileIdx = th * tilesW + tw;
                    int cell = ocBase + tileIdx;

                    // Gather transformed tile values from element-major layout
                    for (int elem = 0; elem < 16; elem++)
                        m[elem] = transformed[elem * ocTileSize + cell];

                    // Closed-form temp = At @ m (2x4), zero multiplies
                    float t00 = m[0] + m[4] + m[8];
                    float t01 = m[1] + m[5] + m[9];
                    float t02 = m[2] + m[6] + m[10];
                    float t03 = m[3] + m[7] + m[11];
                    float t10 = m[4] - m[8] - m[12];
                    float t11 = m[5] - m[9] - m[13];
                    float t12 = m[6] - m[10] - m[14];
                    float t13 = m[7] - m[11] - m[15];

                    // Closed-form result = temp @ A (2x2), zero multiplies
                    float y00 = t00 + t01 + t02;
                    float y01 = t01 - t02 - t03;
                    float y10 = t10 + t11 + t12;
                    float y11 = t11 - t12 - t13;

                    int outW = tw * 2;
                    if (fullH && outW + 1 < outputW)
                    {
                        int r0 = channelOffset + outH * outputW + outW;
                        output[r0] = y00;
                        output[r0 + 1] = y01;
                        output[r0 + outputW] = y10;
                        output[r0 + outputW + 1] = y11;
                    }
                    else
                    {
                        if (outH < outputH)
                        {
                            int r0 = channelOffset + outH * outputW + outW;
                            if (outW < outputW) output[r0] = y00;
                            if (outW + 1 < outputW) output[r0 + 1] = y01;
                        }
                        if (outH + 1 < outputH)
                        {
                            int r1 = channelOffset + (outH + 1) * outputW + outW;
                            if (outW < outputW) output[r1] = y10;
                            if (outW + 1 < outputW) output[r1 + 1] = y11;
                        }
                    }
                }
            }
        }
    }

    private static void ExtractTile(
        ReadOnlySpan<float> input,
        int channelOffset,
        int height,
        int width,
        int startH,
        int startW,
        Span<float> tile)
    {
        for (int i = 0; i < 4; i++)
        {
            int ih = startH + i;
            for (int j = 0; j < 4; j++)
            {
                int iw = startW + j;
                if (ih >= 0 && ih < height && iw >= 0 && iw < width)
                {
                    tile[i * 4 + j] = input[channelOffset + ih * width + iw];
                }
                else
                {
                    tile[i * 4 + j] = 0f;
                }
            }
        }
    }

    // Small matrix multiply routines (unrolled for performance)
    [MethodImpl(Hot)]
    private static void MatMul4x3_3x3(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c)
    {
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                float sum = 0;
                for (int k = 0; k < 3; k++)
                {
                    sum += a[i * 3 + k] * b[k * 3 + j];
                }
                c[i * 3 + j] = sum;
            }
        }
    }

    [MethodImpl(Hot)]
    private static void MatMul4x3_3x4(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c)
    {
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                float sum = 0;
                for (int k = 0; k < 3; k++)
                {
                    sum += a[i * 3 + k] * b[k * 4 + j];
                }
                c[i * 4 + j] = sum;
            }
        }
    }

    [MethodImpl(Hot)]
    private static void MatMul4x4_4x4(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c)
    {
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                float sum = 0;
                for (int k = 0; k < 4; k++)
                {
                    sum += a[i * 4 + k] * b[k * 4 + j];
                }
                c[i * 4 + j] = sum;
            }
        }
    }

    [MethodImpl(Hot)]
    private static void MatMul2x4_4x4(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c)
    {
        for (int i = 0; i < 2; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                float sum = 0;
                for (int k = 0; k < 4; k++)
                {
                    sum += a[i * 4 + k] * b[k * 4 + j];
                }
                c[i * 4 + j] = sum;
            }
        }
    }

    [MethodImpl(Hot)]
    private static void MatMul2x4_4x2(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c)
    {
        for (int i = 0; i < 2; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                float sum = 0;
                for (int k = 0; k < 4; k++)
                {
                    sum += a[i * 4 + k] * b[k * 2 + j];
                }
                c[i * 2 + j] = sum;
            }
        }
    }
}
