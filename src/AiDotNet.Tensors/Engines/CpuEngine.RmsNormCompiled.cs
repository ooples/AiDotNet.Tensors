// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <summary>
    /// Executes float32 RMSNorm directly into <paramref name="output"/> (and optional <paramref name="rmsOutput"/>)
    /// using AVX2/Vector256 SIMD when available, with zero intermediate heap allocations during compiled replay.
    /// </summary>
    internal static bool TryExecuteRmsNormFloatInto(
        Tensor<float> input,
        Tensor<float> gamma,
        float epsilon,
        Tensor<float> output,
        Tensor<float>? rmsOutput = null)
    {
        if (input is null || gamma is null || output is null)
            return false;
        int fs = gamma.Length;
        if (fs <= 0 || input.Length <= 0 || input.Length != output.Length || input.Length % fs != 0)
            return false;
        int rows = input.Length / fs;
        if (rmsOutput is not null && rmsOutput.Length != rows)
            return false;
        if (output._gpuBuffer is not null || output.HasPendingGpuData || !output.IsContiguous)
            return false;
        if (rmsOutput is not null && (rmsOutput._gpuBuffer is not null || rmsOutput.HasPendingGpuData || !rmsOutput.IsContiguous))
            return false;

        var xArr = input.GetCpuBackingForStridedRead(out int xOff);
        var gArr = gamma.GetCpuBackingForStridedRead(out int gOff);
        var oArr = output.GetCpuBackingForContiguousWrite(out int oOff);
        if (xArr is null || gArr is null || oArr is null || !input.IsContiguous || !gamma.IsContiguous)
            return false;

        float[]? rArr = null;
        int rOff = 0;
        if (rmsOutput is not null)
        {
            rArr = rmsOutput.GetCpuBackingForContiguousWrite(out rOff);
            if (rArr is null)
                return false;
        }

        // Aliasing guard: if output aliases input or gamma, stage through a pooled array.
        if (ReferenceEquals(oArr, xArr) || ReferenceEquals(oArr, gArr))
            return false;

        float invFs = 1f / fs;
        CpuParallelSettings.ParallelForOrSerial(0, rows, input.Length, [MethodImpl(Hot)] (b) =>
        {
            RmsNormForwardFloatRow(xArr, xOff + b * fs, gArr, gOff, oArr, oOff + b * fs, rArr, rOff + b, fs, invFs, epsilon);
        });

        output.IncrementVersion();
        rmsOutput?.IncrementVersion();
        return true;
    }

    [MethodImpl(Hot)]
    private static void RmsNormForwardFloatRow(
        float[] x,
        int xRowOff,
        float[] gamma,
        int gOff,
        float[] y,
        int yRowOff,
        float[]? rmsOut,
        int rIdx,
        int fs,
        float invFs,
        float eps)
    {
        float sumSq = 0f;
        int f = 0;
#if NET8_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated && fs >= 2 * Vector256<float>.Count)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            for (; f + 2 * Vector256<float>.Count <= fs; f += 2 * Vector256<float>.Count)
            {
                var v0 = Vector256.LoadUnsafe(ref x[xRowOff + f]);
                var v1 = Vector256.LoadUnsafe(ref x[xRowOff + f + 8]);
                acc0 += v0 * v0;
                acc1 += v1 * v1;
            }
            sumSq = Vector256.Sum(acc0 + acc1);
        }
#endif
        for (; f < fs; f++)
        {
            float val = x[xRowOff + f];
            sumSq += val * val;
        }

#if NET8_0_OR_GREATER
        float rmsVal = MathF.Sqrt(sumSq * invFs + eps);
#else
        float rmsVal = (float)Math.Sqrt(sumSq * invFs + eps);
#endif
        if (rmsOut is not null)
            rmsOut[rIdx] = rmsVal;

        float invRms = 1f / rmsVal;
        f = 0;
#if NET8_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated && fs >= Vector256<float>.Count)
        {
            var vInv = Vector256.Create(invRms);
            for (; f + Vector256<float>.Count <= fs; f += Vector256<float>.Count)
            {
                var vx = Vector256.LoadUnsafe(ref x[xRowOff + f]);
                var vg = Vector256.LoadUnsafe(ref gamma[gOff + f]);
                (vg * (vx * vInv)).StoreUnsafe(ref y[yRowOff + f]);
            }
        }
#endif
        for (; f < fs; f++)
        {
            y[yRowOff + f] = gamma[gOff + f] * (x[xRowOff + f] * invRms);
        }
    }

    /// <summary>
    /// Compiled-graph backward wrapper for RMSNorm: writes float32 host gradients directly into pre-allocated
    /// <see cref="GradTarget"/> buffers without allocating intermediate gradient arrays, and delegates GPU or
    /// higher-order paths to <see cref="BackwardFunctions{T}.RMSNormBackward"/>.
    /// </summary>
    internal static void RmsNormBackwardGraph<T>(
        Tensor<T> gradOutput,
        Tensor<T>[] inputs,
        Tensor<T> output,
        object[] savedState,
        IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (typeof(T) == typeof(float)
            && !BackwardFunctions<T>.CreatesGraph
            && !engine.Is<DirectGpuTensorEngine>()
            && TryRmsNormBackwardCompiledFloat(
                (Tensor<float>)(object)gradOutput,
                (Tensor<float>)(object)inputs[0],
                (Tensor<float>)(object)inputs[1],
                (Tensor<float>)(object)savedState[0],
                engine,
                (Dictionary<Tensor<float>, Tensor<float>>)(object)grads))
        {
            return;
        }

        BackwardFunctions<T>.RMSNormBackward(gradOutput, inputs, output, savedState, engine, grads);
    }

    private static bool TryRmsNormBackwardCompiledFloat(
        Tensor<float> gradOutput,
        Tensor<float> input,
        Tensor<float> gamma,
        Tensor<float> rms,
        IEngine engine,
        Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        bool needX = DifferentiableOps.IsGradientRequired(input);
        bool needG = DifferentiableOps.IsGradientRequired(gamma);
        if (!needX && !needG)
            return true;

        int fs = gamma.Length;
        if (fs <= 0 || input.Length <= 0 || input.Length % fs != 0)
            return false;
        int rows = input.Length / fs;
        if (rms.Length != rows)
            return false;

        var x = ReadableBacking(input, out int xOff);
        var gm = ReadableBacking(gamma, out int gmOff);
        var dy = ReadableBacking(gradOutput, out int dyOff);
        var rmsArr = ReadableBacking(rms, out int rmsOff);
        if (xOff != 0 || gmOff != 0 || dyOff != 0 || rmsOff != 0)
            return false;

        bool distinct = !ReferenceEquals(input, gamma);
        var dX = GradTarget(needX, input, grads, engine, distinct);
        var dG = GradTarget(needG, gamma, grads, engine, distinct);

        if (needG && dG.Array is { } dgArr)
        {
            if (dG.Offset == 0)
            {
                if (dG.Overwrite)
                    Array.Clear(dgArr, 0, fs);
                RmsNormBackwardAccumGamma(dy, x, rmsArr, dgArr, rows, fs);
            }
            else
            {
                var tempG = System.Buffers.ArrayPool<float>.Shared.Rent(fs);
                try
                {
                    Array.Clear(tempG, 0, fs);
                    RmsNormBackwardAccumGamma(dy, x, rmsArr, tempG, rows, fs);
                    if (dG.Overwrite)
                        Array.Copy(tempG, 0, dgArr, dG.Offset, fs);
                    else
                        Axpy(1f, tempG, 0, dgArr, dG.Offset, fs);
                }
                finally
                {
                    System.Buffers.ArrayPool<float>.Shared.Return(tempG);
                }
            }
        }

        if (needX && dX.Array is { } dxArr)
        {
            float invFs = 1f / fs;
            int dxOff = dX.Offset;
            bool overwrite = dX.Overwrite;
            CpuParallelSettings.ParallelForOrSerial(0, rows, (long)rows * fs,
                b => RmsNormBackwardInputRowInto(dy, x, gm, rmsArr, dxArr, dxOff, overwrite, b, fs, invFs));
        }

        dX.Commit(grads, input, engine);
        dG.Commit(grads, gamma, engine);
        return true;
    }

    [MethodImpl(Hot)]
    private static void RmsNormBackwardInputRowInto(
        float[] gradOut,
        float[] input,
        float[] gamma,
        float[] rms,
        float[] gradInput,
        int dxBaseOff,
        bool overwrite,
        int b,
        int fs,
        float invFs)
    {
        if (overwrite && dxBaseOff == 0)
        {
            RmsNormBackwardInputRow(gradOut, input, gamma, rms, gradInput, b, fs, invFs);
            return;
        }

        int off = b * fs;
        int dstOff = dxBaseOff + off;
        float invRms = 1f / rms[b];
        float sumCorrection = 0f;
        int f = 0;
#if NET8_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated && fs >= 2 * Vector256<float>.Count)
        {
            var vInv = Vector256.Create(invRms);
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            for (; f + 2 * Vector256<float>.Count <= fs; f += 2 * Vector256<float>.Count)
            {
                acc0 += Vector256.LoadUnsafe(ref gamma[f]) * Vector256.LoadUnsafe(ref gradOut[off + f])
                    * (Vector256.LoadUnsafe(ref input[off + f]) * vInv);
                acc1 += Vector256.LoadUnsafe(ref gamma[f + 8]) * Vector256.LoadUnsafe(ref gradOut[off + f + 8])
                    * (Vector256.LoadUnsafe(ref input[off + f + 8]) * vInv);
            }
            sumCorrection = Vector256.Sum(acc0 + acc1);
        }
#endif
        for (; f < fs; f++)
            sumCorrection += gamma[f] * gradOut[off + f] * (input[off + f] * invRms);
        float meanCorrection = sumCorrection * invFs;

        f = 0;
#if NET8_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated && fs >= Vector256<float>.Count)
        {
            var vInv = Vector256.Create(invRms);
            var vMean = Vector256.Create(meanCorrection);
            for (; f + Vector256<float>.Count <= fs; f += Vector256<float>.Count)
            {
                var scaledGrad = Vector256.LoadUnsafe(ref gamma[f]) * Vector256.LoadUnsafe(ref gradOut[off + f]);
                var xHat = Vector256.LoadUnsafe(ref input[off + f]) * vInv;
                var delta = (scaledGrad - xHat * vMean) * vInv;
                if (overwrite)
                    delta.StoreUnsafe(ref gradInput[dstOff + f]);
                else
                    (Vector256.LoadUnsafe(ref gradInput[dstOff + f]) + delta).StoreUnsafe(ref gradInput[dstOff + f]);
            }
        }
#endif
        for (; f < fs; f++)
        {
            float scaledGrad = gamma[f] * gradOut[off + f];
            float xHat = input[off + f] * invRms;
            float delta = (scaledGrad - xHat * meanCorrection) * invRms;
            if (overwrite)
                gradInput[dstOff + f] = delta;
            else
                gradInput[dstOff + f] += delta;
        }
    }

    [ThreadStatic]
    private static float[]? t_lnMeanScratch;

    [ThreadStatic]
    private static float[]? t_lnVarScratch;

    /// <summary>
    /// Executes float32 LayerNorm directly into <paramref name="output"/> using SIMD with zero heap allocations
    /// during steady-state compiled inference replay.
    /// </summary>
    internal static bool TryExecuteLayerNormFloatInto(
        Tensor<float> input,
        Tensor<float> gamma,
        Tensor<float> beta,
        float epsilon,
        Tensor<float> output)
    {
        if (input is null || gamma is null || beta is null || output is null)
            return false;
        int fs = gamma.Length;
        if (fs <= 0 || beta.Length != fs || input.Length <= 0 || input.Length != output.Length || input.Length % fs != 0)
            return false;
        if (output._gpuBuffer is not null || output.HasPendingGpuData || !output.IsContiguous)
            return false;
        if (!input.IsContiguous || !gamma.IsContiguous || !beta.IsContiguous)
            return false;

        var xArr = input.GetCpuBackingForStridedRead(out int xOff);
        var gArr = gamma.GetCpuBackingForStridedRead(out int gOff);
        var bArr = beta.GetCpuBackingForStridedRead(out int bOff);
        var oArr = output.GetCpuBackingForContiguousWrite(out int oOff);
        if (xArr is null || gArr is null || bArr is null || oArr is null)
            return false;
        if (ReferenceEquals(oArr, xArr) || ReferenceEquals(oArr, gArr) || ReferenceEquals(oArr, bArr))
            return false;

        int rows = input.Length / fs;
        if (xOff == 0 && gOff == 0 && bOff == 0 && oOff == 0)
        {
            var meanScratch = t_lnMeanScratch;
            if (meanScratch is null || meanScratch.Length < rows)
            {
                meanScratch = new float[rows];
                t_lnMeanScratch = meanScratch;
            }
            var varScratch = t_lnVarScratch;
            if (varScratch is null || varScratch.Length < rows)
            {
                varScratch = new float[rows];
                t_lnVarScratch = varScratch;
            }
            ProcessBatchesSimd(xArr, gArr, bArr, oArr, meanScratch, varScratch, rows, fs, epsilon);
            output.IncrementVersion();
            return true;
        }

        float invFs = 1f / fs;
        CpuParallelSettings.ParallelForOrSerial(0, rows, input.Length, [MethodImpl(Hot)] (r) =>
        {
            int xr = xOff + r * fs;
            int yr = oOff + r * fs;
            float sum = 0f;
            for (int f = 0; f < fs; f++)
                sum += xArr[xr + f];
            float mean = sum * invFs;
            float sumSq = 0f;
            for (int f = 0; f < fs; f++)
            {
                float diff = xArr[xr + f] - mean;
                sumSq += diff * diff;
            }
#if NET8_0_OR_GREATER
            float invStd = 1f / MathF.Sqrt(sumSq * invFs + epsilon);
#else
            float invStd = 1f / (float)Math.Sqrt(sumSq * invFs + epsilon);
#endif
            for (int f = 0; f < fs; f++)
                oArr[yr + f] = gArr[gOff + f] * ((xArr[xr + f] - mean) * invStd) + bArr[bOff + f];
        });
        output.IncrementVersion();
        return true;
    }
}
