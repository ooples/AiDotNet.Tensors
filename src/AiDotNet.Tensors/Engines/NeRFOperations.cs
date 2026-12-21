using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Provides vectorized implementations of Neural Radiance Fields operations.
/// These operations are shared between CPU and GPU engines.
/// </summary>
public static class NeRFOperations
{
    #region Positional Encoding

    /// <summary>
    /// Computes positional encoding for Neural Radiance Fields.
    /// Vectorized implementation using SIMD when possible.
    /// </summary>
    public static Tensor<T> PositionalEncoding<T>(Tensor<T> positions, int numFrequencies)
    {
        if (positions == null) throw new ArgumentNullException(nameof(positions));
        if (positions._shape.Length != 2)
            throw new ArgumentException("Positions must be 2D tensor [N, D].", nameof(positions));
        if (numFrequencies <= 0)
            throw new ArgumentOutOfRangeException(nameof(numFrequencies), "Number of frequencies must be positive.");

        var numOps = MathHelper.GetNumericOperations<T>();
        int numPoints = positions._shape[0];
        int inputDim = positions._shape[1];
        int outputDim = inputDim * 2 * numFrequencies;

        var result = new T[numPoints * outputDim];

        // Precompute frequency values: 2^l * π for l = 0 to numFrequencies-1
        var frequencies = ArrayPool<double>.Shared.Rent(numFrequencies);
        try
        {
            double freqScale = Math.PI;
            for (int l = 0; l < numFrequencies; l++)
            {
                frequencies[l] = freqScale;
                freqScale *= 2.0;
            }

            if (typeof(T) == typeof(float))
            {
                var posF = (Tensor<float>)(object)positions;
                var posCont = posF.IsContiguous ? posF : posF.Contiguous();
                ReadOnlyMemory<float> posMem = posCont.ReadOnlyData;
                var resF = (float[])(object)result;
                CpuParallelSettings.ParallelForOrSerial(0, numPoints, (long)numPoints * outputDim, n =>
                {
                    var posSpan = posMem.Span;
                    int posOffset = n * inputDim;
                    int outOffset = n * outputDim;
                    for (int d = 0; d < inputDim; d++)
                    {
                        double value = posSpan[posOffset + d];
                        int dimOffset = outOffset + d * 2 * numFrequencies;
                        for (int l = 0; l < numFrequencies; l++)
                        {
                            double angle = frequencies[l] * value;
                            int idx = dimOffset + l * 2;
                            resF[idx] = (float)Math.Sin(angle);
                            resF[idx + 1] = (float)Math.Cos(angle);
                        }
                    }
                });
                return new Tensor<T>(result, [numPoints, outputDim]);
            }

            if (typeof(T) == typeof(double))
            {
                var posD = (Tensor<double>)(object)positions;
                var posCont = posD.IsContiguous ? posD : posD.Contiguous();
                ReadOnlyMemory<double> posMem = posCont.ReadOnlyData;
                var resD = (double[])(object)result;
                CpuParallelSettings.ParallelForOrSerial(0, numPoints, (long)numPoints * outputDim, n =>
                {
                    var posSpan = posMem.Span;
                    int posOffset = n * inputDim;
                    int outOffset = n * outputDim;
                    for (int d = 0; d < inputDim; d++)
                    {
                        double value = posSpan[posOffset + d];
                        int dimOffset = outOffset + d * 2 * numFrequencies;
                        for (int l = 0; l < numFrequencies; l++)
                        {
                            double angle = frequencies[l] * value;
                            int idx = dimOffset + l * 2;
                            resD[idx] = Math.Sin(angle);
                            resD[idx + 1] = Math.Cos(angle);
                        }
                    }
                });
                return new Tensor<T>(result, [numPoints, outputDim]);
            }

            // Vectorized parallel computation
            AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numPoints, numPoints, n =>
            {
                int posOffset = n * inputDim;
                int outOffset = n * outputDim;

                for (int d = 0; d < inputDim; d++)
                {
                    double value = numOps.ToDouble(positions.GetFlat(posOffset + d));
                    int dimOffset = outOffset + d * 2 * numFrequencies;

                    for (int l = 0; l < numFrequencies; l++)
                    {
                        double angle = frequencies[l] * value;
                        int idx = dimOffset + l * 2;
                        result[idx] = numOps.FromDouble(Math.Sin(angle));
                        result[idx + 1] = numOps.FromDouble(Math.Cos(angle));
                    }
                }
            });

            return new Tensor<T>(result, [numPoints, outputDim]);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(frequencies);
        }
    }

    /// <summary>
    /// Computes the backward pass for positional encoding.
    /// </summary>
    public static Tensor<T> PositionalEncodingBackward<T>(
        Tensor<T> positions,
        Tensor<T> encodedGradient,
        int numFrequencies)
    {
        if (positions == null) throw new ArgumentNullException(nameof(positions));
        if (encodedGradient == null) throw new ArgumentNullException(nameof(encodedGradient));

        var numOps = MathHelper.GetNumericOperations<T>();
        int numPoints = positions._shape[0];
        int inputDim = positions._shape[1];
        int outputDim = inputDim * 2 * numFrequencies;

        if (encodedGradient._shape[1] != outputDim)
            throw new ArgumentException("Encoded gradient dimension mismatch.", nameof(encodedGradient));

        var result = new T[numPoints * inputDim];

        var frequencies = ArrayPool<double>.Shared.Rent(numFrequencies);
        try
        {
            double freqScale = Math.PI;
            for (int l = 0; l < numFrequencies; l++)
            {
                frequencies[l] = freqScale;
                freqScale *= 2.0;
            }

            if (typeof(T) == typeof(float))
            {
                var posF = (Tensor<float>)(object)positions;
                var gradF = (Tensor<float>)(object)encodedGradient;
                var posCont = posF.IsContiguous ? posF : posF.Contiguous();
                var gradCont = gradF.IsContiguous ? gradF : gradF.Contiguous();
                ReadOnlyMemory<float> posMem = posCont.ReadOnlyData;
                ReadOnlyMemory<float> gradMem = gradCont.ReadOnlyData;
                var resF = (float[])(object)result;
                CpuParallelSettings.ParallelForOrSerial(0, numPoints, (long)numPoints * outputDim, n =>
                {
                    var posSpan = posMem.Span;
                    var gradSpan = gradMem.Span;
                    int posOffset = n * inputDim;
                    int gradOffset = n * outputDim;
                    for (int d = 0; d < inputDim; d++)
                    {
                        double value = posSpan[posOffset + d];
                        int dimGradOffset = gradOffset + d * 2 * numFrequencies;
                        double gradSum = 0.0;
                        for (int l = 0; l < numFrequencies; l++)
                        {
                            double freq = frequencies[l];
                            double angle = freq * value;
                            int idx = dimGradOffset + l * 2;
                            gradSum += gradSpan[idx] * freq * Math.Cos(angle) - gradSpan[idx + 1] * freq * Math.Sin(angle);
                        }
                        resF[posOffset + d] = (float)gradSum;
                    }
                });
                return new Tensor<T>(result, [numPoints, inputDim]);
            }

            if (typeof(T) == typeof(double))
            {
                var posD = (Tensor<double>)(object)positions;
                var gradD = (Tensor<double>)(object)encodedGradient;
                var posCont = posD.IsContiguous ? posD : posD.Contiguous();
                var gradCont = gradD.IsContiguous ? gradD : gradD.Contiguous();
                ReadOnlyMemory<double> posMem = posCont.ReadOnlyData;
                ReadOnlyMemory<double> gradMem = gradCont.ReadOnlyData;
                var resD = (double[])(object)result;
                CpuParallelSettings.ParallelForOrSerial(0, numPoints, (long)numPoints * outputDim, n =>
                {
                    var posSpan = posMem.Span;
                    var gradSpan = gradMem.Span;
                    int posOffset = n * inputDim;
                    int gradOffset = n * outputDim;
                    for (int d = 0; d < inputDim; d++)
                    {
                        double value = posSpan[posOffset + d];
                        int dimGradOffset = gradOffset + d * 2 * numFrequencies;
                        double gradSum = 0.0;
                        for (int l = 0; l < numFrequencies; l++)
                        {
                            double freq = frequencies[l];
                            double angle = freq * value;
                            int idx = dimGradOffset + l * 2;
                            gradSum += gradSpan[idx] * freq * Math.Cos(angle) - gradSpan[idx + 1] * freq * Math.Sin(angle);
                        }
                        resD[posOffset + d] = gradSum;
                    }
                });
                return new Tensor<T>(result, [numPoints, inputDim]);
            }

            AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numPoints, numPoints, n =>
            {
                int posOffset = n * inputDim;
                int gradOffset = n * outputDim;
                int outOffset = n * inputDim;

                for (int d = 0; d < inputDim; d++)
                {
                    double value = numOps.ToDouble(positions.GetFlat(posOffset + d));
                    int dimGradOffset = gradOffset + d * 2 * numFrequencies;
                    double gradSum = 0.0;

                    for (int l = 0; l < numFrequencies; l++)
                    {
                        double freq = frequencies[l];
                        double angle = freq * value;
                        int idx = dimGradOffset + l * 2;

                        double gradSin = numOps.ToDouble(encodedGradient.GetFlat(idx));
                        double gradCos = numOps.ToDouble(encodedGradient.GetFlat(idx + 1));

                        // d/dx sin(f*x) = f*cos(f*x)
                        // d/dx cos(f*x) = -f*sin(f*x)
                        gradSum += gradSin * freq * Math.Cos(angle);
                        gradSum += gradCos * (-freq) * Math.Sin(angle);
                    }

                    result[outOffset + d] = numOps.FromDouble(gradSum);
                }
            });

            return new Tensor<T>(result, [numPoints, inputDim]);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(frequencies);
        }
    }

    #endregion

    #region Volume Rendering

    /// <summary>
    /// Performs volume rendering along rays using alpha compositing.
    /// Vectorized implementation for efficient batch processing.
    /// </summary>
    public static Tensor<T> VolumeRendering<T>(
        Tensor<T> rgbSamples,
        Tensor<T> densitySamples,
        Tensor<T> tValues)
    {
        if (rgbSamples == null) throw new ArgumentNullException(nameof(rgbSamples));
        if (densitySamples == null) throw new ArgumentNullException(nameof(densitySamples));
        if (tValues == null) throw new ArgumentNullException(nameof(tValues));

        var numOps = MathHelper.GetNumericOperations<T>();

        // Infer dimensions from input shapes
        int numRays, numSamples;
        if (rgbSamples._shape.Length == 3)
        {
            numRays = rgbSamples._shape[0];
            numSamples = rgbSamples._shape[1];
        }
        else if (rgbSamples._shape.Length == 2)
        {
            // Flat format: [numRays * numSamples, 3]
            int totalSamples = rgbSamples._shape[0];
            numSamples = tValues._shape[1];
            numRays = totalSamples / numSamples;
        }
        else
        {
            throw new ArgumentException("RGB samples must be 2D or 3D tensor.", nameof(rgbSamples));
        }

        var colors = new T[numRays * 3];

        if (typeof(T) == typeof(float))
        {
            var rgbF = (Tensor<float>)(object)rgbSamples;
            var denF = (Tensor<float>)(object)densitySamples;
            var tvF = (Tensor<float>)(object)tValues;
            var rgbC = rgbF.IsContiguous ? rgbF : rgbF.Contiguous();
            var denC = denF.IsContiguous ? denF : denF.Contiguous();
            var tvC = tvF.IsContiguous ? tvF : tvF.Contiguous();
            ReadOnlyMemory<float> rgbMem = rgbC.ReadOnlyData;
            ReadOnlyMemory<float> denMem = denC.ReadOnlyData;
            ReadOnlyMemory<float> tvMem = tvC.ReadOnlyData;
            var colF = (float[])(object)colors;
            CpuParallelSettings.ParallelForOrSerial(0, numRays, (long)numRays * numSamples, r =>
            {
                var rgbSpan = rgbMem.Span;
                var denSpan = denMem.Span;
                var tvSpan = tvMem.Span;
                double transmittance = 1.0;
                double accumR = 0.0, accumG = 0.0, accumB = 0.0;
                int rayBase = r * numSamples;
                for (int s = 0; s < numSamples; s++)
                {
                    double t0 = tvSpan[rayBase + s];
                    double t1 = (s + 1 < numSamples) ? tvSpan[rayBase + s + 1] : t0 + 0.01;
                    double deltaT = Math.Max(0.0, t1 - t0);
                    double alpha = 1.0 - Math.Exp(-denSpan[rayBase + s] * deltaT);
                    if (alpha <= 1e-10) continue;
                    int rgbBase = (rayBase + s) * 3;
                    double w = transmittance * alpha;
                    accumR += w * rgbSpan[rgbBase];
                    accumG += w * rgbSpan[rgbBase + 1];
                    accumB += w * rgbSpan[rgbBase + 2];
                    transmittance *= (1.0 - alpha);
                    if (transmittance < 1e-4) break;
                }
                int outIdx = r * 3;
                colF[outIdx] = (float)accumR;
                colF[outIdx + 1] = (float)accumG;
                colF[outIdx + 2] = (float)accumB;
            });
            return new Tensor<T>(colors, [numRays, 3]);
        }

        if (typeof(T) == typeof(double))
        {
            var rgbD = (Tensor<double>)(object)rgbSamples;
            var denD = (Tensor<double>)(object)densitySamples;
            var tvD = (Tensor<double>)(object)tValues;
            var rgbC = rgbD.IsContiguous ? rgbD : rgbD.Contiguous();
            var denC = denD.IsContiguous ? denD : denD.Contiguous();
            var tvC = tvD.IsContiguous ? tvD : tvD.Contiguous();
            ReadOnlyMemory<double> rgbMem = rgbC.ReadOnlyData;
            ReadOnlyMemory<double> denMem = denC.ReadOnlyData;
            ReadOnlyMemory<double> tvMem = tvC.ReadOnlyData;
            var colD = (double[])(object)colors;
            CpuParallelSettings.ParallelForOrSerial(0, numRays, (long)numRays * numSamples, r =>
            {
                var rgbSpan = rgbMem.Span;
                var denSpan = denMem.Span;
                var tvSpan = tvMem.Span;
                double transmittance = 1.0;
                double accumR = 0.0, accumG = 0.0, accumB = 0.0;
                int rayBase = r * numSamples;
                for (int s = 0; s < numSamples; s++)
                {
                    double t0 = tvSpan[rayBase + s];
                    double t1 = (s + 1 < numSamples) ? tvSpan[rayBase + s + 1] : t0 + 0.01;
                    double deltaT = Math.Max(0.0, t1 - t0);
                    double alpha = 1.0 - Math.Exp(-denSpan[rayBase + s] * deltaT);
                    if (alpha <= 1e-10) continue;
                    int rgbBase = (rayBase + s) * 3;
                    double w = transmittance * alpha;
                    accumR += w * rgbSpan[rgbBase];
                    accumG += w * rgbSpan[rgbBase + 1];
                    accumB += w * rgbSpan[rgbBase + 2];
                    transmittance *= (1.0 - alpha);
                    if (transmittance < 1e-4) break;
                }
                int outIdx = r * 3;
                colD[outIdx] = accumR;
                colD[outIdx + 1] = accumG;
                colD[outIdx + 2] = accumB;
            });
            return new Tensor<T>(colors, [numRays, 3]);
        }

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numRays, (long)numRays * numSamples, r =>
        {
            double transmittance = 1.0;
            double accumR = 0.0, accumG = 0.0, accumB = 0.0;

            for (int s = 0; s < numSamples; s++)
            {
                // Get t values for delta computation
                double t0 = numOps.ToDouble(tValues.GetFlat(r * numSamples + s));
                double t1 = (s + 1 < numSamples)
                    ? numOps.ToDouble(tValues.GetFlat(r * numSamples + s + 1))
                    : t0 + 0.01; // Small default delta for last sample
                double deltaT = Math.Max(0.0, t1 - t0);

                // Get density (sigma)
                int densityIdx = r * numSamples + s;
                double sigma = numOps.ToDouble(densitySamples.GetFlat(densityIdx));

                // Compute alpha from density: alpha = 1 - exp(-sigma * delta)
                double alpha = 1.0 - Math.Exp(-sigma * deltaT);
                if (alpha <= 1e-10) continue;

                // Get RGB values
                int rgbBaseIdx;
                if (rgbSamples._shape.Length == 3)
                {
                    rgbBaseIdx = (r * numSamples + s) * 3;
                }
                else
                {
                    rgbBaseIdx = (r * numSamples + s) * 3;
                }

                double rVal = numOps.ToDouble(rgbSamples.GetFlat(rgbBaseIdx));
                double gVal = numOps.ToDouble(rgbSamples.GetFlat(rgbBaseIdx + 1));
                double bVal = numOps.ToDouble(rgbSamples.GetFlat(rgbBaseIdx + 2));

                // Accumulate: C += T * alpha * c
                accumR += transmittance * alpha * rVal;
                accumG += transmittance * alpha * gVal;
                accumB += transmittance * alpha * bVal;

                // Update transmittance: T *= (1 - alpha)
                transmittance *= (1.0 - alpha);

                // Early termination if transmittance is very small
                if (transmittance < 1e-4) break;
            }

            int outIdx = r * 3;
            colors[outIdx] = numOps.FromDouble(accumR);
            colors[outIdx + 1] = numOps.FromDouble(accumG);
            colors[outIdx + 2] = numOps.FromDouble(accumB);
        });

        return new Tensor<T>(colors, [numRays, 3]);
    }

    /// <summary>
    /// Computes the backward pass for volume rendering.
    /// </summary>
    public static void VolumeRenderingBackward<T>(
        Tensor<T> rgbSamples,
        Tensor<T> densitySamples,
        Tensor<T> tValues,
        Tensor<T> outputGradient,
        out Tensor<T> rgbGradient,
        out Tensor<T> densityGradient)
    {
        if (rgbSamples == null) throw new ArgumentNullException(nameof(rgbSamples));
        if (densitySamples == null) throw new ArgumentNullException(nameof(densitySamples));
        if (tValues == null) throw new ArgumentNullException(nameof(tValues));
        if (outputGradient == null) throw new ArgumentNullException(nameof(outputGradient));

        var numOps = MathHelper.GetNumericOperations<T>();

        int numRays = tValues._shape[0];
        int numSamples = tValues._shape[1];

        var rgbGrad = new T[numRays * numSamples * 3];
        var densityGrad = new T[numRays * numSamples];

        if (typeof(T) == typeof(float))
        {
            var rgbF = (Tensor<float>)(object)rgbSamples;
            var denF = (Tensor<float>)(object)densitySamples;
            var tvF = (Tensor<float>)(object)tValues;
            var outGF = (Tensor<float>)(object)outputGradient;
            var rgbC = rgbF.IsContiguous ? rgbF : rgbF.Contiguous();
            var denC = denF.IsContiguous ? denF : denF.Contiguous();
            var tvC = tvF.IsContiguous ? tvF : tvF.Contiguous();
            var outGC = outGF.IsContiguous ? outGF : outGF.Contiguous();
            ReadOnlyMemory<float> rgbMem = rgbC.ReadOnlyData;
            ReadOnlyMemory<float> denMem = denC.ReadOnlyData;
            ReadOnlyMemory<float> tvMem = tvC.ReadOnlyData;
            ReadOnlyMemory<float> outGMem = outGC.ReadOnlyData;
            var rgbGradF = (float[])(object)rgbGrad;
            var denGradF = (float[])(object)densityGrad;
            CpuParallelSettings.ParallelForOrSerial(0, numRays, (long)numRays * numSamples, r =>
            {
                var pool = ArrayPool<double>.Shared;
                var transmittances = pool.Rent(numSamples);
                var alphas = pool.Rent(numSamples);
                var deltas = pool.Rent(numSamples);
                var weightedColors = pool.Rent(numSamples);
                try
                {
                    var rgbSpan = rgbMem.Span;
                    var denSpan = denMem.Span;
                    var tvSpan = tvMem.Span;
                    var outGSpan = outGMem.Span;
                    int rayBase = r * numSamples;
                    double gradR = outGSpan[r * 3];
                    double gradG = outGSpan[r * 3 + 1];
                    double gradB = outGSpan[r * 3 + 2];

                    double T = 1.0;
                    for (int s = 0; s < numSamples; s++)
                    {
                        transmittances[s] = T;
                        double t0 = tvSpan[rayBase + s];
                        double t1 = (s + 1 < numSamples) ? tvSpan[rayBase + s + 1] : t0 + 0.01;
                        double d = Math.Max(0.0, t1 - t0);
                        deltas[s] = d;
                        double alpha = 1.0 - Math.Exp(-denSpan[rayBase + s] * d);
                        alphas[s] = alpha;
                        int rgbIdx = (rayBase + s) * 3;
                        weightedColors[s] = gradR * rgbSpan[rgbIdx] + gradG * rgbSpan[rgbIdx + 1] + gradB * rgbSpan[rgbIdx + 2];
                        T *= (1.0 - alpha);
                    }

                    // O(N) reverse suffix-sum pass: suffix = sum_{j > s} T_j * alpha_j * weightedColors[j].
                    double suffix = 0.0;
                    for (int s = numSamples - 1; s >= 0; s--)
                    {
                        double Ti = transmittances[s];
                        double ai = alphas[s];
                        double di = deltas[s];
                        double dL_dci = Ti * ai;
                        int rgbIdx = (rayBase + s) * 3;
                        rgbGradF[rgbIdx] = (float)(dL_dci * gradR);
                        rgbGradF[rgbIdx + 1] = (float)(dL_dci * gradG);
                        rgbGradF[rgbIdx + 2] = (float)(dL_dci * gradB);

                        double dAlpha_dSigma = di * (1.0 - ai);
                        double dL_dAlpha_direct = Ti * weightedColors[s];
                        double dL_dAlpha_indirect = Math.Abs(1.0 - ai) > 1e-10 ? (-suffix / (1.0 - ai)) : 0.0;
                        denGradF[rayBase + s] = (float)((dL_dAlpha_direct + dL_dAlpha_indirect) * dAlpha_dSigma);
                        suffix += Ti * ai * weightedColors[s];
                    }
                }
                finally
                {
                    pool.Return(transmittances);
                    pool.Return(alphas);
                    pool.Return(deltas);
                    pool.Return(weightedColors);
                }
            });
            rgbGradient = new Tensor<T>(rgbGrad, [numRays * numSamples, 3]);
            densityGradient = new Tensor<T>(densityGrad, [numRays * numSamples, 1]);
            return;
        }

        if (typeof(T) == typeof(double))
        {
            var rgbD = (Tensor<double>)(object)rgbSamples;
            var denD = (Tensor<double>)(object)densitySamples;
            var tvD = (Tensor<double>)(object)tValues;
            var outGD = (Tensor<double>)(object)outputGradient;
            var rgbC = rgbD.IsContiguous ? rgbD : rgbD.Contiguous();
            var denC = denD.IsContiguous ? denD : denD.Contiguous();
            var tvC = tvD.IsContiguous ? tvD : tvD.Contiguous();
            var outGC = outGD.IsContiguous ? outGD : outGD.Contiguous();
            ReadOnlyMemory<double> rgbMem = rgbC.ReadOnlyData;
            ReadOnlyMemory<double> denMem = denC.ReadOnlyData;
            ReadOnlyMemory<double> tvMem = tvC.ReadOnlyData;
            ReadOnlyMemory<double> outGMem = outGC.ReadOnlyData;
            var rgbGradD = (double[])(object)rgbGrad;
            var denGradD = (double[])(object)densityGrad;
            CpuParallelSettings.ParallelForOrSerial(0, numRays, (long)numRays * numSamples, r =>
            {
                var pool = ArrayPool<double>.Shared;
                var transmittances = pool.Rent(numSamples);
                var alphas = pool.Rent(numSamples);
                var deltas = pool.Rent(numSamples);
                var weightedColors = pool.Rent(numSamples);
                try
                {
                    var rgbSpan = rgbMem.Span;
                    var denSpan = denMem.Span;
                    var tvSpan = tvMem.Span;
                    var outGSpan = outGMem.Span;
                    int rayBase = r * numSamples;
                    double gradR = outGSpan[r * 3];
                    double gradG = outGSpan[r * 3 + 1];
                    double gradB = outGSpan[r * 3 + 2];

                    double T = 1.0;
                    for (int s = 0; s < numSamples; s++)
                    {
                        transmittances[s] = T;
                        double t0 = tvSpan[rayBase + s];
                        double t1 = (s + 1 < numSamples) ? tvSpan[rayBase + s + 1] : t0 + 0.01;
                        double d = Math.Max(0.0, t1 - t0);
                        deltas[s] = d;
                        double alpha = 1.0 - Math.Exp(-denSpan[rayBase + s] * d);
                        alphas[s] = alpha;
                        int rgbIdx = (rayBase + s) * 3;
                        weightedColors[s] = gradR * rgbSpan[rgbIdx] + gradG * rgbSpan[rgbIdx + 1] + gradB * rgbSpan[rgbIdx + 2];
                        T *= (1.0 - alpha);
                    }

                    double suffix = 0.0;
                    for (int s = numSamples - 1; s >= 0; s--)
                    {
                        double Ti = transmittances[s];
                        double ai = alphas[s];
                        double di = deltas[s];
                        double dL_dci = Ti * ai;
                        int rgbIdx = (rayBase + s) * 3;
                        rgbGradD[rgbIdx] = dL_dci * gradR;
                        rgbGradD[rgbIdx + 1] = dL_dci * gradG;
                        rgbGradD[rgbIdx + 2] = dL_dci * gradB;

                        double dAlpha_dSigma = di * (1.0 - ai);
                        double dL_dAlpha_direct = Ti * weightedColors[s];
                        double dL_dAlpha_indirect = Math.Abs(1.0 - ai) > 1e-10 ? (-suffix / (1.0 - ai)) : 0.0;
                        denGradD[rayBase + s] = (dL_dAlpha_direct + dL_dAlpha_indirect) * dAlpha_dSigma;
                        suffix += Ti * ai * weightedColors[s];
                    }
                }
                finally
                {
                    pool.Return(transmittances);
                    pool.Return(alphas);
                    pool.Return(deltas);
                    pool.Return(weightedColors);
                }
            });
            rgbGradient = new Tensor<T>(rgbGrad, [numRays * numSamples, 3]);
            densityGradient = new Tensor<T>(densityGrad, [numRays * numSamples, 1]);
            return;
        }

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numRays, (long)numRays * numSamples, r =>
        {
            // Forward pass to cache transmittance and alpha values
            var transmittances = new double[numSamples];
            var alphas = new double[numSamples];
            var deltas = new double[numSamples];

            double T = 1.0;
            for (int s = 0; s < numSamples; s++)
            {
                transmittances[s] = T;

                double t0 = numOps.ToDouble(tValues.GetFlat(r * numSamples + s));
                double t1 = (s + 1 < numSamples)
                    ? numOps.ToDouble(tValues.GetFlat(r * numSamples + s + 1))
                    : t0 + 0.01;
                deltas[s] = Math.Max(0.0, t1 - t0);

                double sigma = numOps.ToDouble(densitySamples.GetFlat(r * numSamples + s));
                double alpha = 1.0 - Math.Exp(-sigma * deltas[s]);
                alphas[s] = alpha;

                T *= (1.0 - alpha);
            }

            // Get output gradient for this ray
            double gradR = numOps.ToDouble(outputGradient.GetFlat(r * 3));
            double gradG = numOps.ToDouble(outputGradient.GetFlat(r * 3 + 1));
            double gradB = numOps.ToDouble(outputGradient.GetFlat(r * 3 + 2));

            // Compute weighted colors for all samples (needed for transmittance gradient)
            var weightedColors = new double[numSamples];
            for (int s = 0; s < numSamples; s++)
            {
                int rgbIdx = (r * numSamples + s) * 3;
                double rVal = numOps.ToDouble(rgbSamples.GetFlat(rgbIdx));
                double gVal = numOps.ToDouble(rgbSamples.GetFlat(rgbIdx + 1));
                double bVal = numOps.ToDouble(rgbSamples.GetFlat(rgbIdx + 2));
                weightedColors[s] = gradR * rVal + gradG * gVal + gradB * bVal;
            }

            // Backward pass with full gradient computation
            for (int s = 0; s < numSamples; s++)
            {
                double Ti = transmittances[s];
                double ai = alphas[s];
                double di = deltas[s];

                int rgbIdx = (r * numSamples + s) * 3;
                double rVal = numOps.ToDouble(rgbSamples.GetFlat(rgbIdx));
                double gVal = numOps.ToDouble(rgbSamples.GetFlat(rgbIdx + 1));
                double bVal = numOps.ToDouble(rgbSamples.GetFlat(rgbIdx + 2));

                // dL/dc_i = T_i * alpha_i * dL/dC
                double dL_dci = Ti * ai;
                rgbGrad[rgbIdx] = numOps.FromDouble(dL_dci * gradR);
                rgbGrad[rgbIdx + 1] = numOps.FromDouble(dL_dci * gradG);
                rgbGrad[rgbIdx + 2] = numOps.FromDouble(dL_dci * gradB);

                // Full gradient for density: dL/dσ_i = dL/dα_i * dα_i/dσ_i + Σ_{j>i} dL/dT_j * dT_j/dα_i * dα_i/dσ_i
                // where dα/dσ = δ * (1 - α) and dT_j/dα_i = -T_j / (1 - α_i) for j > i
                double dAlpha_dSigma = di * (1.0 - ai);

                // Direct contribution: gradient through this sample's alpha
                double dL_dAlpha_direct = Ti * weightedColors[s];

                // Indirect contribution: effect on subsequent samples through transmittance
                // dL/dα_i (indirect) = -Σ_{j>i} T_j * α_j * (dL/dC · c_j) / (1 - α_i)
                double dL_dAlpha_indirect = 0.0;
                if (Math.Abs(1.0 - ai) > 1e-10) // Avoid division by zero
                {
                    double Tj = Ti * (1.0 - ai); // T_{i+1}
                    for (int j = s + 1; j < numSamples; j++)
                    {
                        double aj = alphas[j];
                        dL_dAlpha_indirect -= Tj * aj * weightedColors[j];
                        Tj *= (1.0 - aj);
                    }
                    dL_dAlpha_indirect /= (1.0 - ai);
                }

                double dL_dSigma = (dL_dAlpha_direct + dL_dAlpha_indirect) * dAlpha_dSigma;
                densityGrad[r * numSamples + s] = numOps.FromDouble(dL_dSigma);
            }
        });

        rgbGradient = new Tensor<T>(rgbGrad, [numRays * numSamples, 3]);
        densityGradient = new Tensor<T>(densityGrad, [numRays * numSamples, 1]);
    }

    #endregion

    #region Ray Sampling

    /// <summary>
    /// Samples points uniformly along rays.
    /// </summary>
    public static (Tensor<T> positions, Tensor<T> directions, Tensor<T> tValues) SampleRayPoints<T>(
        Tensor<T> rayOrigins,
        Tensor<T> rayDirections,
        T nearBound,
        T farBound,
        int numSamples,
        bool stratified = true)
    {
        if (rayOrigins == null) throw new ArgumentNullException(nameof(rayOrigins));
        if (rayDirections == null) throw new ArgumentNullException(nameof(rayDirections));
        if (numSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(numSamples), "Number of samples must be positive.");

        var numOps = MathHelper.GetNumericOperations<T>();
        int numRays = rayOrigins._shape[0];

        double near = numOps.ToDouble(nearBound);
        double far = numOps.ToDouble(farBound);
        double step = (far - near) / numSamples;

        var positions = new T[numRays * numSamples * 3];
        var directions = new T[numRays * numSamples * 3];
        var tVals = new T[numRays * numSamples];

        // Use thread-local random for stratified sampling
        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numRays, (long)numRays * numSamples,
            () => RandomHelper.CreateSeededRandom(Environment.TickCount ^ Thread.CurrentThread.ManagedThreadId),
            (r, state, random) =>
            {
                double ox = numOps.ToDouble(rayOrigins.GetFlat(r * 3));
                double oy = numOps.ToDouble(rayOrigins.GetFlat(r * 3 + 1));
                double oz = numOps.ToDouble(rayOrigins.GetFlat(r * 3 + 2));
                double dx = numOps.ToDouble(rayDirections.GetFlat(r * 3));
                double dy = numOps.ToDouble(rayDirections.GetFlat(r * 3 + 1));
                double dz = numOps.ToDouble(rayDirections.GetFlat(r * 3 + 2));

                for (int s = 0; s < numSamples; s++)
                {
                    double t;
                    if (stratified)
                    {
                        double t0 = near + step * s;
                        double t1 = t0 + step;
                        t = t0 + random.NextDouble() * (t1 - t0);
                    }
                    else
                    {
                        t = near + step * (s + 0.5);
                    }

                    int idx = (r * numSamples + s) * 3;
                    positions[idx] = numOps.FromDouble(ox + t * dx);
                    positions[idx + 1] = numOps.FromDouble(oy + t * dy);
                    positions[idx + 2] = numOps.FromDouble(oz + t * dz);

                    directions[idx] = rayDirections.GetFlat(r * 3);
                    directions[idx + 1] = rayDirections.GetFlat(r * 3 + 1);
                    directions[idx + 2] = rayDirections.GetFlat(r * 3 + 2);

                    tVals[r * numSamples + s] = numOps.FromDouble(t);
                }

                return random;
            },
            _ => { });

        return (
            new Tensor<T>(positions, [numRays * numSamples, 3]),
            new Tensor<T>(directions, [numRays * numSamples, 3]),
            new Tensor<T>(tVals, [numRays, numSamples])
        );
    }

    /// <summary>
    /// Performs importance sampling based on density weights.
    /// </summary>
    public static Tensor<T> ImportanceSampling<T>(
        Tensor<T> tValuesCoarse,
        Tensor<T> weightsCoarse,
        int numFineSamples)
    {
        if (tValuesCoarse == null) throw new ArgumentNullException(nameof(tValuesCoarse));
        if (weightsCoarse == null) throw new ArgumentNullException(nameof(weightsCoarse));
        if (numFineSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(numFineSamples), "Number of fine samples must be positive.");
        if (tValuesCoarse.Rank != 2 || weightsCoarse.Rank != 2)
            throw new ArgumentException("Importance sampling expects rank-2 [numRays, numCoarseSamples] tensors.");
        if (tValuesCoarse._shape[0] != weightsCoarse._shape[0] ||
            tValuesCoarse._shape[1] != weightsCoarse._shape[1])
            throw new ArgumentException("Coarse t-values and weights must have identical shapes.");
        if (tValuesCoarse._shape[1] <= 0)
            throw new ArgumentException("Importance sampling requires at least one coarse sample per ray.");

        if (typeof(T) == typeof(float))
        {
            var result = ImportanceSamplingFloat(
                (Tensor<float>)(object)tValuesCoarse,
                (Tensor<float>)(object)weightsCoarse,
                numFineSamples);
            return (Tensor<T>)(object)result;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        int numRays = tValuesCoarse._shape[0];
        int numCoarseSamples = tValuesCoarse._shape[1];

        var fineTValues = new T[numRays * numFineSamples];

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numRays, (long)numRays * numFineSamples,
            () => RandomHelper.CreateSeededRandom(Environment.TickCount ^ Thread.CurrentThread.ManagedThreadId),
            (r, state, random) =>
            {
                int coarseOffset = r * numCoarseSamples;

                // Compute CDF from weights
                var cdf = new double[numCoarseSamples];
                double weightSum = 0.0;
                for (int s = 0; s < numCoarseSamples; s++)
                {
                    weightSum += Math.Max(0.0, numOps.ToDouble(weightsCoarse.GetFlat(coarseOffset + s)));
                }

                if (weightSum <= 1e-10)
                {
                    // Uniform sampling if weights are zero
                    double tMin = numOps.ToDouble(tValuesCoarse.GetFlat(coarseOffset));
                    double tMax = numOps.ToDouble(tValuesCoarse.GetFlat(coarseOffset + numCoarseSamples - 1));
                    for (int i = 0; i < numFineSamples; i++)
                    {
                        double u = (i + random.NextDouble()) / numFineSamples;
                        fineTValues[r * numFineSamples + i] = numOps.FromDouble(tMin + u * (tMax - tMin));
                    }
                }
                else
                {
                    double accum = 0.0;
                    for (int s = 0; s < numCoarseSamples; s++)
                    {
                        accum += Math.Max(0.0, numOps.ToDouble(weightsCoarse.GetFlat(coarseOffset + s))) / weightSum;
                        cdf[s] = accum;
                    }

                    // Inverse CDF sampling
                    for (int i = 0; i < numFineSamples; i++)
                    {
                        double u = (i + random.NextDouble()) / numFineSamples;

                        // Binary search in CDF
                        int idx = 0;
                        while (idx < numCoarseSamples - 1 && u > cdf[idx])
                        {
                            idx++;
                        }

                        double t;
                        if (idx == 0)
                        {
                            // At first bin, use the coarse bin value directly (no interpolation possible)
                            t = numOps.ToDouble(tValuesCoarse.GetFlat(coarseOffset));
                        }
                        else
                        {
                            // Linear interpolation between adjacent bins
                            double cdfPrev = cdf[idx - 1];
                            double cdfCurr = cdf[idx];
                            double t0 = numOps.ToDouble(tValuesCoarse.GetFlat(coarseOffset + idx - 1));
                            double t1 = numOps.ToDouble(tValuesCoarse.GetFlat(coarseOffset + idx));

                            double denom = cdfCurr - cdfPrev;
                            t = denom > 1e-10 ? t0 + (u - cdfPrev) / denom * (t1 - t0) : t0;
                        }
                        fineTValues[r * numFineSamples + i] = numOps.FromDouble(t);
                    }
                }

                return random;
            },
            _ => { });

        return new Tensor<T>(fineTValues, [numRays, numFineSamples]);
    }

    private static Tensor<float> ImportanceSamplingFloat(
        Tensor<float> tValuesCoarse,
        Tensor<float> weightsCoarse,
        int numFineSamples)
    {
        int numRays = tValuesCoarse._shape[0];
        int numCoarseSamples = tValuesCoarse._shape[1];
        using var tValuesLease = tValuesCoarse.Lease();
        var tValues = tValuesLease.Span;
        using var weightsLease = weightsCoarse.Lease();
        var weights = weightsLease.Span;
        var output = new float[checked(numRays * numFineSamples)];

        for (int ray = 0; ray < numRays; ray++)
        {
            int coarseOffset = ray * numCoarseSamples;
            float weightSum = 0f;
            for (int s = 0; s < numCoarseSamples; s++)
            {
                float weight = weights[coarseOffset + s];
                if (weight > 0f) weightSum += weight;
            }

            for (int sample = 0; sample < numFineSamples; sample++)
            {
                int outputIndex = ray * numFineSamples + sample;
                uint bits = ImportanceSamplingHash(
                    DirectGpu.GpuRandomSeed.StatelessImportanceSampling ^
                    unchecked((uint)outputIndex * 747796405u + 2891336453u));
                float random = (bits >> 8) * (1f / 16777216f);
                float u = (sample + random) / numFineSamples;

                if (weightSum <= 1e-10f)
                {
                    float tMin = tValues[coarseOffset];
                    float tMax = tValues[coarseOffset + numCoarseSamples - 1];
                    output[outputIndex] = tMin + u * (tMax - tMin);
                    continue;
                }

                float previous = 0f;
                float current = 0f;
                int index = 0;
                for (int s = 0; s < numCoarseSamples; s++)
                {
                    float weight = weights[coarseOffset + s];
                    if (weight > 0f) current += weight / weightSum;
                    index = s;
                    if (u <= current || s == numCoarseSamples - 1) break;
                    previous = current;
                }

                if (index == 0)
                {
                    output[outputIndex] = tValues[coarseOffset];
                    continue;
                }

                float denominator = current - previous;
                float t0 = tValues[coarseOffset + index - 1];
                float t1 = tValues[coarseOffset + index];
                output[outputIndex] = denominator > 1e-10f
                    ? t0 + ((u - previous) / denominator) * (t1 - t0)
                    : t0;
            }
        }

        return new Tensor<float>(output, [numRays, numFineSamples]);
    }

    private static uint ImportanceSamplingHash(uint value)
    {
        value ^= value >> 16;
        value = unchecked(value * 0x7feb352du);
        value ^= value >> 15;
        value = unchecked(value * 0x846ca68bu);
        return value ^ (value >> 16);
    }

    /// <summary>
    /// Generates camera rays for image rendering.
    /// </summary>
    public static (Tensor<T> origins, Tensor<T> directions) GenerateCameraRays<T>(
        Vector<T> cameraPosition,
        Matrix<T> cameraRotation,
        int imageWidth,
        int imageHeight,
        T focalLength)
    {
        if (cameraPosition == null) throw new ArgumentNullException(nameof(cameraPosition));
        if (cameraRotation == null) throw new ArgumentNullException(nameof(cameraRotation));
        if (imageWidth <= 0) throw new ArgumentOutOfRangeException(nameof(imageWidth));
        if (imageHeight <= 0) throw new ArgumentOutOfRangeException(nameof(imageHeight));

        var numOps = MathHelper.GetNumericOperations<T>();
        int numRays = imageWidth * imageHeight;

        var origins = new T[numRays * 3];
        var directions = new T[numRays * 3];

        double f = numOps.ToDouble(focalLength);
        double cx = (imageWidth - 1) * 0.5;
        double cy = (imageHeight - 1) * 0.5;

        // Extract rotation matrix elements
        double r00 = numOps.ToDouble(cameraRotation[0, 0]);
        double r01 = numOps.ToDouble(cameraRotation[0, 1]);
        double r02 = numOps.ToDouble(cameraRotation[0, 2]);
        double r10 = numOps.ToDouble(cameraRotation[1, 0]);
        double r11 = numOps.ToDouble(cameraRotation[1, 1]);
        double r12 = numOps.ToDouble(cameraRotation[1, 2]);
        double r20 = numOps.ToDouble(cameraRotation[2, 0]);
        double r21 = numOps.ToDouble(cameraRotation[2, 1]);
        double r22 = numOps.ToDouble(cameraRotation[2, 2]);

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, imageHeight, (long)imageHeight * imageWidth, y =>
        {
            for (int x = 0; x < imageWidth; x++)
            {
                // Pixel to camera space direction
                double px = (x - cx) / f;
                double py = (y - cy) / f;
                double pz = 1.0;

                // Rotate to world space
                double dx = r00 * px + r01 * py + r02 * pz;
                double dy = r10 * px + r11 * py + r12 * pz;
                double dz = r20 * px + r21 * py + r22 * pz;

                // Normalize direction
                double norm = Math.Sqrt(dx * dx + dy * dy + dz * dz);
                if (norm > 0)
                {
                    double inv = 1.0 / norm;
                    dx *= inv;
                    dy *= inv;
                    dz *= inv;
                }

                int idx = (y * imageWidth + x) * 3;
                origins[idx] = cameraPosition[0];
                origins[idx + 1] = cameraPosition[1];
                origins[idx + 2] = cameraPosition[2];
                directions[idx] = numOps.FromDouble(dx);
                directions[idx + 1] = numOps.FromDouble(dy);
                directions[idx + 2] = numOps.FromDouble(dz);
            }
        });

        return (
            new Tensor<T>(origins, [numRays, 3]),
            new Tensor<T>(directions, [numRays, 3])
        );
    }

    #endregion
}
