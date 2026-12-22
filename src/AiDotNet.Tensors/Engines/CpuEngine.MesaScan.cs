using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <inheritdoc />
    public virtual Tensor<T> MesaScanForward<T>(
        Tensor<T> q,
        Tensor<T> k,
        Tensor<T> v,
        Tensor<T> initialWeights,
        T regularization,
        int numHeads)
    {
        ValidateMesaScan(q, k, v, initialWeights, regularization, numHeads,
            out int batch, out int time, out int model, out int headDim);

        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
        {
            var capturedQ = q;
            var capturedK = k;
            var capturedV = v;
            var capturedInitialWeights = initialWeights;
            T capturedRegularization = regularization;
            int capturedNumHeads = numHeads;
            return scope.RecordVariadic(
                LazyNodeType.Custom,
                "MesaScanForward",
                new[] { q, k, v, initialWeights },
                new[] { batch, time, model },
                (eng, output) =>
                {
                    var result = eng.MesaScanForward(
                        capturedQ, capturedK, capturedV, capturedInitialWeights,
                        capturedRegularization, capturedNumHeads);
                    DirectGpuTensorEngine.CopyResultInto(eng, result, output);
                },
                MesaScanBackward<T>,
                new object[] { regularization!, numHeads });
        }

        var output = new Tensor<T>(new[] { batch, time, model });
        if (typeof(T) == typeof(float))
        {
            MesaForwardFloatStable(
                (float[])(object)q.GetDataArray()!, (float[])(object)k.GetDataArray()!,
                (float[])(object)v.GetDataArray()!, (float[])(object)initialWeights.GetDataArray()!,
                (float[])(object)output.GetDataArrayForWrite(), (float)(object)regularization!,
                batch, time, model, numHeads, headDim);
        }
        else
        {
            MesaForwardCore(
                q.GetDataArray()!, k.GetDataArray()!, v.GetDataArray()!,
                initialWeights.GetDataArray(), output.GetDataArrayForWrite(), regularization,
                batch, time, model, numHeads, headDim);
        }

        if (DifferentiableOps.IsRecording<T>())
        {
            object regBox = regularization is object boxed
                ? boxed
                : throw new ArgumentNullException(nameof(regularization));
            DifferentiableOps.RecordIfActive<T>(
                "MesaScanForward", output,
                new[] { q, k, v, initialWeights },
                MesaScanBackward<T>,
                savedState: new object[] { regBox, numHeads });
        }

        return output;
    }

    private static void ValidateMesaScan<T>(
        Tensor<T> q, Tensor<T> k, Tensor<T> v, Tensor<T> initialWeights,
        T regularization, int numHeads,
        out int batch, out int time, out int model, out int headDim)
    {
        if (q is null) throw new ArgumentNullException(nameof(q));
        if (k is null) throw new ArgumentNullException(nameof(k));
        if (v is null) throw new ArgumentNullException(nameof(v));
        if (initialWeights is null) throw new ArgumentNullException(nameof(initialWeights));
        if (q.Rank != 3)
            throw new ArgumentException("q must be rank-3 [batch,time,model].", nameof(q));
        EnsureSameShape(q, k, nameof(k));
        EnsureSameShape(q, v, nameof(v));
        if (numHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(numHeads), "numHeads must be positive.");

        batch = q.Shape[0];
        time = q.Shape[1];
        model = q.Shape[2];
        if (batch <= 0 || time <= 0 || model <= 0 || model % numHeads != 0)
            throw new ArgumentException(
                $"q dimensions must be positive and model ({model}) divisible by numHeads ({numHeads}).",
                nameof(q));
        headDim = model / numHeads;

        if (initialWeights.Rank != 3 || initialWeights.Shape[0] != numHeads ||
            initialWeights.Shape[1] != headDim || initialWeights.Shape[2] != headDim)
            throw new ArgumentException(
                $"initialWeights must have shape [{numHeads},{headDim},{headDim}].",
                nameof(initialWeights));

        var ops = MathHelper.GetNumericOperations<T>();
        if (!ops.GreaterThan(regularization, ops.Zero))
            throw new ArgumentOutOfRangeException(nameof(regularization), "regularization must be positive.");
    }

    private static void ReturnMesaBuffer<T>(T[] buffer)
    {
        if (buffer.Length == 0) return;
#if NETCOREAPP2_1_OR_GREATER || NETSTANDARD2_1_OR_GREATER
        ArrayPool<T>.Shared.Return(buffer, RuntimeHelpers.IsReferenceOrContainsReferences<T>());
#else
        ArrayPool<T>.Shared.Return(buffer, !typeof(T).IsValueType);
#endif
    }

    private static double[] RentMesaDoubles(float[] source)
    {
        int length = source.Length;
        if (length == 0) return Array.Empty<double>();
        double[] result = ArrayPool<double>.Shared.Rent(length);
        for (int i = 0; i < length; i++) result[i] = source[i];
        return result;
    }

    private static void MesaForwardCore<T>(
        T[] q, T[] k, T[] v, T[] w0, T[] output, T regularization,
        int batch, int time, int model, int heads, int dim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T invLambda = ops.Divide(ops.One, regularization);
        int matrixSize = dim * dim;

        T[] weights = ArrayPool<T>.Shared.Rent(matrixSize);
        T[] covariance = Array.Empty<T>();
        T[] pk = Array.Empty<T>();
        T[] error = Array.Empty<T>();
        T[] row = Array.Empty<T>();
        try
        {
            covariance = ArrayPool<T>.Shared.Rent(matrixSize);
            pk = ArrayPool<T>.Shared.Rent(dim);
            error = ArrayPool<T>.Shared.Rent(dim);
            row = ArrayPool<T>.Shared.Rent(dim);
            for (int b = 0; b < batch; b++)
            {
                for (int h = 0; h < heads; h++)
                {
                    int w0Base = h * matrixSize;
                    Array.Copy(w0, w0Base, weights, 0, matrixSize);
                    Array.Clear(covariance, 0, matrixSize);
                    for (int i = 0; i < dim; i++) covariance[i * dim + i] = invLambda;

                    for (int t = 0; t < time; t++)
                    {
                        int vectorBase = (b * time + t) * model + h * dim;
                        for (int i = 0; i < dim; i++)
                        {
                            T sum = ops.Zero;
                            for (int j = 0; j < dim; j++)
                                sum = ops.Add(sum, ops.Multiply(covariance[i * dim + j], k[vectorBase + j]));
                            pk[i] = sum;
                        }

                        T denominator = ops.One;
                        for (int i = 0; i < dim; i++)
                            denominator = ops.Add(denominator, ops.Multiply(k[vectorBase + i], pk[i]));
                        for (int i = 0; i < dim; i++)
                            for (int j = 0; j < dim; j++)
                                covariance[i * dim + j] = ops.Subtract(
                                    covariance[i * dim + j],
                                    ops.Divide(ops.Multiply(pk[i], pk[j]), denominator));

                        for (int i = 0; i < dim; i++)
                        {
                            T prediction = ops.Zero;
                            for (int j = 0; j < dim; j++)
                                prediction = ops.Add(prediction, ops.Multiply(weights[i * dim + j], k[vectorBase + j]));
                            error[i] = ops.Subtract(prediction, v[vectorBase + i]);
                        }
                        for (int j = 0; j < dim; j++)
                        {
                            T sum = ops.Zero;
                            for (int i = 0; i < dim; i++)
                                sum = ops.Add(sum, ops.Multiply(k[vectorBase + i], covariance[i * dim + j]));
                            row[j] = sum;
                        }
                        for (int i = 0; i < dim; i++)
                            for (int j = 0; j < dim; j++)
                                weights[i * dim + j] = ops.Subtract(
                                    weights[i * dim + j], ops.Multiply(error[i], row[j]));

                        for (int i = 0; i < dim; i++)
                        {
                            T sum = ops.Zero;
                            for (int j = 0; j < dim; j++)
                                sum = ops.Add(sum, ops.Multiply(weights[i * dim + j], q[vectorBase + j]));
                            output[vectorBase + i] = sum;
                        }
                    }
                }
            }
        }
        finally
        {
            ReturnMesaBuffer(row);
            ReturnMesaBuffer(error);
            ReturnMesaBuffer(pk);
            ReturnMesaBuffer(covariance);
            ReturnMesaBuffer(weights);
        }
    }

    [MethodImpl(Hot)]
    private static void MesaForwardFloatStable(
        float[] q, float[] k, float[] v, float[] w0, float[] output, float regularization,
        int batch, int time, int model, int heads, int dim)
    {
        // Recursive least squares is especially sensitive when lambda is small (MesaNet defaults
        // to 0.01). Accumulating P/W updates in float can lose enough precision that a subsequent
        // projection amplifies the VJP error by orders of magnitude. Keep the public storage and
        // result float32, but perform the sequential state evolution in float64, like mixed-precision
        // optimizers keep their master state in FP32 for FP16 parameters.
        double[] qDouble = RentMesaDoubles(q);
        double[] kDouble = Array.Empty<double>();
        double[] vDouble = Array.Empty<double>();
        double[] w0Double = Array.Empty<double>();
        double[] outputDouble = Array.Empty<double>();
        try
        {
            kDouble = RentMesaDoubles(k);
            vDouble = RentMesaDoubles(v);
            w0Double = RentMesaDoubles(w0);
            outputDouble = output.Length == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(output.Length);

            MesaForwardCore(
                qDouble, kDouble, vDouble, w0Double, outputDouble, regularization,
                batch, time, model, heads, dim);

            for (int i = 0; i < output.Length; i++)
                output[i] = (float)outputDouble[i];
        }
        finally
        {
            ReturnMesaBuffer(outputDouble);
            ReturnMesaBuffer(w0Double);
            ReturnMesaBuffer(vDouble);
            ReturnMesaBuffer(kDouble);
            ReturnMesaBuffer(qDouble);
        }
    }

    protected static void MesaScanBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var q = inputs[0];
        var k = inputs[1];
        var v = inputs[2];
        var w0 = inputs[3];
        T regularization = (T)savedState[0];
        int heads = (int)savedState[1];
        int batch = q.Shape[0], time = q.Shape[1], model = q.Shape[2], dim = model / heads;

        // Under create-graph the gradient must itself be differentiable: differentiate the scan written as recorded ops.
        if (BackwardFunctions<T>.CreatesGraph && MesaScanBackwardCreateGraph<T>(gradOutput, inputs, engine, grads, q, k, v, w0, regularization, heads))
            return;

        var dq = new Tensor<T>(q.Shape.ToArray());
        var dk = new Tensor<T>(k.Shape.ToArray());
        var dv = new Tensor<T>(v.Shape.ToArray());
        var dw0 = new Tensor<T>(w0.Shape.ToArray());
        if (typeof(T) == typeof(float))
        {
            MesaBackwardFloatStable(
                (float[])(object)gradOutput.GetDataArray()!, (float[])(object)q.GetDataArray()!,
                (float[])(object)k.GetDataArray()!, (float[])(object)v.GetDataArray()!,
                (float[])(object)w0.GetDataArray()!, (float[])(object)dq.GetDataArray()!,
                (float[])(object)dk.GetDataArray()!, (float[])(object)dv.GetDataArray()!,
                (float[])(object)dw0.GetDataArray()!, (float)(object)regularization!,
                batch, time, model, heads, dim);
        }
        else
        {
            MesaBackwardCore(
                gradOutput.GetDataArray()!, q.GetDataArray()!, k.GetDataArray()!, v.GetDataArray()!,
                w0.GetDataArray()!, dq.GetDataArray()!, dk.GetDataArray()!, dv.GetDataArray()!,
                dw0.GetDataArray()!, regularization, batch, time, model, heads, dim);
        }

        if (DifferentiableOps.IsGradientRequired(q)) DifferentiableOps.AccumulateGrad(grads, q, dq, engine);
        if (DifferentiableOps.IsGradientRequired(k)) DifferentiableOps.AccumulateGrad(grads, k, dk, engine);
        if (DifferentiableOps.IsGradientRequired(v)) DifferentiableOps.AccumulateGrad(grads, v, dv, engine);
        if (DifferentiableOps.IsGradientRequired(w0)) DifferentiableOps.AccumulateGrad(grads, w0, dw0, engine);
    }

    // The create-graph path of MesaScanBackward, kept out of it so its first-order path allocates no closure.
    private static bool MesaScanBackwardCreateGraph<T>(
            Tensor<T> gradOutput,
            Tensor<T>[] inputs,
            IEngine engine,
            Dictionary<Tensor<T>, Tensor<T>> grads,
            Tensor<T> q,
            Tensor<T> k,
            Tensor<T> v,
            Tensor<T> w0,
            T regularization,
            int heads)
        => BackwardFunctions<T>.TryCompositeBackward(gradOutput, inputs, engine, grads,
            e => MesaScanComposite(e, q, k, v, w0, MathHelper.GetNumericOperations<T>().ToDouble(regularization), heads));

    // The recursive-least-squares scan as recorded ops, per head (P_0 = I/λ, W_0 = initialWeights[h]):
    // p = P k, P ← P - p pᵀ / (1 + kᵀ p), W ← W - (W k - v)(kᵀ P), y = W q.
    private static Tensor<T> MesaScanComposite<T>(IEngine e, Tensor<T> q, Tensor<T> k, Tensor<T> v, Tensor<T> w0,
        double regularization, int heads)
    {
        int batch = q.Shape[0], time = q.Shape[1], model = q.Shape[2], dim = model / heads;
        var identity = new T[dim * dim];
        var invLambda = RecordedOps<T>.S(1.0 / regularization);
        for (int i = 0; i < dim; i++) identity[i * dim + i] = invLambda;
        Tensor<T> p = new Tensor<T>(identity, new[] { 1, 1, dim, dim });
        Tensor<T> w = RecordedOps<T>.R(e, w0, 1, heads, dim, dim);
        var ys = new List<Tensor<T>>(time);
        for (int t = 0; t < time; t++)
        {
            var kt = RecordedOps<T>.R(e, RecordedOps<T>.At(e, k, 1, t), batch, heads, dim);
            var kRow = RecordedOps<T>.R(e, kt, batch, heads, 1, dim);
            var kCol = RecordedOps<T>.R(e, kt, batch, heads, dim, 1);
            var pk = RecordedOps<T>.Sum(e, RecordedOps<T>.Mul(e, p, kRow), 3, keep: false);                 // [B, H, D]
            var den = RecordedOps<T>.Shift(e, RecordedOps<T>.Sum(e, e.TensorMultiply(kt, pk), 2, keep: true), 1.0); // [B, H, 1]
            var outer = RecordedOps<T>.Mul(e,
                RecordedOps<T>.R(e, pk, batch, heads, dim, 1), RecordedOps<T>.R(e, pk, batch, heads, 1, dim));
            p = RecordedOps<T>.Sub(e, p, RecordedOps<T>.Div(e, outer, RecordedOps<T>.R(e, den, batch, heads, 1, 1)));
            var err = e.TensorSubtract(RecordedOps<T>.Sum(e, RecordedOps<T>.Mul(e, w, kRow), 3, keep: false),
                RecordedOps<T>.R(e, RecordedOps<T>.At(e, v, 1, t), batch, heads, dim));
            var row = RecordedOps<T>.Sum(e, RecordedOps<T>.Mul(e, p, kCol), 2, keep: false);                // [B, H, D]
            w = RecordedOps<T>.Sub(e, w, RecordedOps<T>.Mul(e,
                RecordedOps<T>.R(e, err, batch, heads, dim, 1), RecordedOps<T>.R(e, row, batch, heads, 1, dim)));
            var qRow = RecordedOps<T>.R(e, RecordedOps<T>.At(e, q, 1, t), batch, heads, 1, dim);
            ys.Add(RecordedOps<T>.R(e, RecordedOps<T>.Sum(e, RecordedOps<T>.Mul(e, w, qRow), 3, keep: false), batch, model));
        }
        return RecordedOps<T>.Stack(e, ys, 1);
    }

    private static void MesaBackwardCore<T>(
        T[] dy, T[] q, T[] k, T[] v, T[] w0,
        T[] dq, T[] dk, T[] dv, T[] dw0, T regularization,
        int batch, int time, int model, int heads, int dim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T invLambda = ops.Divide(ops.One, regularization);
        int matrixSize = dim * dim;
        int trajectorySize = (time + 1) * matrixSize;

        T[] weightTrajectory = ArrayPool<T>.Shared.Rent(trajectorySize);
        T[] covarianceTrajectory = Array.Empty<T>();
        T[] pk = Array.Empty<T>();
        T[] error = Array.Empty<T>();
        T[] row = Array.Empty<T>();
        T[] adjW = Array.Empty<T>();
        T[] adjP = Array.Empty<T>();
        T[] adjWScratch = Array.Empty<T>();
        T[] adjPScratch = Array.Empty<T>();
        T[] adjPk = Array.Empty<T>();
        T[] adjError = Array.Empty<T>();
        T[] adjRow = Array.Empty<T>();
        try
        {
            covarianceTrajectory = ArrayPool<T>.Shared.Rent(trajectorySize);
            pk = ArrayPool<T>.Shared.Rent(dim);
            error = ArrayPool<T>.Shared.Rent(dim);
            row = ArrayPool<T>.Shared.Rent(dim);
            adjW = ArrayPool<T>.Shared.Rent(matrixSize);
            adjP = ArrayPool<T>.Shared.Rent(matrixSize);
            // The reverse loop already swaps its previous-step adjoints in, so the
            // two buffers can simply rotate.
            adjWScratch = ArrayPool<T>.Shared.Rent(matrixSize);
            adjPScratch = ArrayPool<T>.Shared.Rent(matrixSize);
            adjPk = ArrayPool<T>.Shared.Rent(dim);
            adjError = ArrayPool<T>.Shared.Rent(dim);
            adjRow = ArrayPool<T>.Shared.Rent(dim);

            for (int b = 0; b < batch; b++)
            {
                for (int h = 0; h < heads; h++)
                {
                    int w0Base = h * matrixSize;
                    Array.Copy(w0, w0Base, weightTrajectory, 0, matrixSize);
                    Array.Clear(covarianceTrajectory, 0, matrixSize);
                    for (int i = 0; i < dim; i++) covarianceTrajectory[i * dim + i] = invLambda;

                    for (int t = 0; t < time; t++)
                    {
                        int vectorBase = (b * time + t) * model + h * dim;
                        int prev = t * matrixSize, current = prev + matrixSize;
                        for (int i = 0; i < dim; i++)
                        {
                            T sum = ops.Zero;
                            for (int j = 0; j < dim; j++)
                                sum = ops.Add(sum, ops.Multiply(covarianceTrajectory[prev + i * dim + j], k[vectorBase + j]));
                            pk[i] = sum;
                        }
                        T denominator = ops.One;
                        for (int i = 0; i < dim; i++) denominator = ops.Add(denominator, ops.Multiply(k[vectorBase + i], pk[i]));
                        for (int i = 0; i < dim; i++)
                            for (int j = 0; j < dim; j++)
                                covarianceTrajectory[current + i * dim + j] = ops.Subtract(
                                    covarianceTrajectory[prev + i * dim + j],
                                    ops.Divide(ops.Multiply(pk[i], pk[j]), denominator));
                        for (int i = 0; i < dim; i++)
                        {
                            T prediction = ops.Zero;
                            for (int j = 0; j < dim; j++)
                                prediction = ops.Add(prediction, ops.Multiply(weightTrajectory[prev + i * dim + j], k[vectorBase + j]));
                            error[i] = ops.Subtract(prediction, v[vectorBase + i]);
                        }
                        for (int j = 0; j < dim; j++)
                        {
                            T sum = ops.Zero;
                            for (int i = 0; i < dim; i++)
                                sum = ops.Add(sum, ops.Multiply(k[vectorBase + i], covarianceTrajectory[current + i * dim + j]));
                            row[j] = sum;
                        }
                        for (int i = 0; i < dim; i++)
                            for (int j = 0; j < dim; j++)
                                weightTrajectory[current + i * dim + j] = ops.Subtract(
                                    weightTrajectory[prev + i * dim + j], ops.Multiply(error[i], row[j]));
                    }

                    Array.Clear(adjW, 0, matrixSize);
                    Array.Clear(adjP, 0, matrixSize);
                    for (int t = time - 1; t >= 0; t--)
                    {
                        int vectorBase = (b * time + t) * model + h * dim;
                        int prev = t * matrixSize, current = prev + matrixSize;
                        Array.Clear(adjPk, 0, dim);
                        Array.Clear(adjError, 0, dim);
                        Array.Clear(adjRow, 0, dim);

                        // y = W_t q
                        for (int i = 0; i < dim; i++)
                        {
                            T g = dy[vectorBase + i];
                            for (int j = 0; j < dim; j++)
                            {
                                adjW[i * dim + j] = ops.Add(adjW[i * dim + j], ops.Multiply(g, q[vectorBase + j]));
                                dq[vectorBase + j] = ops.Add(dq[vectorBase + j], ops.Multiply(weightTrajectory[current + i * dim + j], g));
                            }
                        }

                        // Recompute forward intermediates for this step.
                        for (int i = 0; i < dim; i++)
                        {
                            T pkValue = ops.Zero;
                            T prediction = ops.Zero;
                            for (int j = 0; j < dim; j++)
                            {
                                pkValue = ops.Add(pkValue, ops.Multiply(covarianceTrajectory[prev + i * dim + j], k[vectorBase + j]));
                                prediction = ops.Add(prediction, ops.Multiply(weightTrajectory[prev + i * dim + j], k[vectorBase + j]));
                            }
                            pk[i] = pkValue;
                            error[i] = ops.Subtract(prediction, v[vectorBase + i]);
                        }
                        T denominator = ops.One;
                        for (int i = 0; i < dim; i++) denominator = ops.Add(denominator, ops.Multiply(k[vectorBase + i], pk[i]));
                        for (int j = 0; j < dim; j++)
                        {
                            T rowValue = ops.Zero;
                            for (int i = 0; i < dim; i++)
                                rowValue = ops.Add(rowValue, ops.Multiply(k[vectorBase + i], covarianceTrajectory[current + i * dim + j]));
                            row[j] = rowValue;
                        }

                        // W_t = W_(t-1) - error row
                        T[] adjWPrev = adjWScratch;
                        Array.Copy(adjW, adjWPrev, matrixSize);
                        for (int i = 0; i < dim; i++)
                            for (int j = 0; j < dim; j++)
                            {
                                adjError[i] = ops.Subtract(adjError[i], ops.Multiply(adjW[i * dim + j], row[j]));
                                adjRow[j] = ops.Subtract(adjRow[j], ops.Multiply(adjW[i * dim + j], error[i]));
                            }

                        // row = k^T P_t
                        for (int i = 0; i < dim; i++)
                            for (int j = 0; j < dim; j++)
                            {
                                dk[vectorBase + i] = ops.Add(dk[vectorBase + i],
                                    ops.Multiply(covarianceTrajectory[current + i * dim + j], adjRow[j]));
                                adjP[i * dim + j] = ops.Add(adjP[i * dim + j],
                                    ops.Multiply(k[vectorBase + i], adjRow[j]));
                            }

                        // error = W_(t-1) k - v
                        for (int i = 0; i < dim; i++)
                        {
                            dv[vectorBase + i] = ops.Subtract(dv[vectorBase + i], adjError[i]);
                            for (int j = 0; j < dim; j++)
                            {
                                adjWPrev[i * dim + j] = ops.Add(adjWPrev[i * dim + j],
                                    ops.Multiply(adjError[i], k[vectorBase + j]));
                                dk[vectorBase + j] = ops.Add(dk[vectorBase + j],
                                    ops.Multiply(weightTrajectory[prev + i * dim + j], adjError[i]));
                            }
                        }

                        // P_t = P_(t-1) - pk pk^T / denominator
                        T[] adjPPrev = adjPScratch;
                        Array.Copy(adjP, adjPPrev, matrixSize);
                        T adjDenominator = ops.Zero;
                        T denominatorSquared = ops.Multiply(denominator, denominator);
                        for (int i = 0; i < dim; i++)
                            for (int j = 0; j < dim; j++)
                            {
                                T g = adjP[i * dim + j];
                                T adjOuter = ops.Divide(ops.Negate(g), denominator);
                                adjPk[i] = ops.Add(adjPk[i], ops.Multiply(adjOuter, pk[j]));
                                adjPk[j] = ops.Add(adjPk[j], ops.Multiply(adjOuter, pk[i]));
                                adjDenominator = ops.Add(adjDenominator,
                                    ops.Divide(ops.Multiply(g, ops.Multiply(pk[i], pk[j])), denominatorSquared));
                            }

                        // denominator = 1 + k^T pk
                        for (int i = 0; i < dim; i++)
                        {
                            dk[vectorBase + i] = ops.Add(dk[vectorBase + i], ops.Multiply(adjDenominator, pk[i]));
                            adjPk[i] = ops.Add(adjPk[i], ops.Multiply(adjDenominator, k[vectorBase + i]));
                        }

                        // pk = P_(t-1) k
                        for (int i = 0; i < dim; i++)
                            for (int j = 0; j < dim; j++)
                            {
                                adjPPrev[i * dim + j] = ops.Add(adjPPrev[i * dim + j],
                                    ops.Multiply(adjPk[i], k[vectorBase + j]));
                                dk[vectorBase + j] = ops.Add(dk[vectorBase + j],
                                    ops.Multiply(covarianceTrajectory[prev + i * dim + j], adjPk[i]));
                            }

                        // Rotate: this step's source buffers become next step's scratch.
                        adjWScratch = adjW;
                        adjPScratch = adjP;
                        adjW = adjWPrev;
                        adjP = adjPPrev;
                    }

                    for (int i = 0; i < matrixSize; i++)
                        dw0[w0Base + i] = ops.Add(dw0[w0Base + i], adjW[i]);
                }
            }
        }
        finally
        {
            ReturnMesaBuffer(adjRow);
            ReturnMesaBuffer(adjError);
            ReturnMesaBuffer(adjPk);
            ReturnMesaBuffer(adjPScratch);
            ReturnMesaBuffer(adjWScratch);
            ReturnMesaBuffer(adjP);
            ReturnMesaBuffer(adjW);
            ReturnMesaBuffer(row);
            ReturnMesaBuffer(error);
            ReturnMesaBuffer(pk);
            ReturnMesaBuffer(covarianceTrajectory);
            ReturnMesaBuffer(weightTrajectory);
        }
    }

    [MethodImpl(Hot)]
    private static void MesaBackwardFloatStable(
        float[] dy, float[] q, float[] k, float[] v, float[] w0,
        float[] dq, float[] dk, float[] dv, float[] dw0, float regularization,
        int batch, int time, int model, int heads, int dim)
    {
        double[] dy64 = RentMesaDoubles(dy);
        double[] q64 = Array.Empty<double>();
        double[] k64 = Array.Empty<double>();
        double[] v64 = Array.Empty<double>();
        double[] w064 = Array.Empty<double>();
        double[] dq64 = Array.Empty<double>();
        double[] dk64 = Array.Empty<double>();
        double[] dv64 = Array.Empty<double>();
        double[] dw064 = Array.Empty<double>();
        try
        {
            q64 = RentMesaDoubles(q);
            k64 = RentMesaDoubles(k);
            v64 = RentMesaDoubles(v);
            w064 = RentMesaDoubles(w0);
            dq64 = dq.Length == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(dq.Length);
            dk64 = dk.Length == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(dk.Length);
            dv64 = dv.Length == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(dv.Length);
            dw064 = dw0.Length == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(dw0.Length);
            if (dq.Length > 0) Array.Clear(dq64, 0, dq.Length);
            if (dk.Length > 0) Array.Clear(dk64, 0, dk.Length);
            if (dv.Length > 0) Array.Clear(dv64, 0, dv.Length);
            if (dw0.Length > 0) Array.Clear(dw064, 0, dw0.Length);
            MesaBackwardCore(
                dy64, q64, k64, v64, w064,
                dq64, dk64, dv64, dw064, (double)regularization,
                batch, time, model, heads, dim);
            for (int i = 0; i < dq.Length; i++) dq[i] = (float)dq64[i];
            for (int i = 0; i < dk.Length; i++) dk[i] = (float)dk64[i];
            for (int i = 0; i < dv.Length; i++) dv[i] = (float)dv64[i];
            for (int i = 0; i < dw0.Length; i++) dw0[i] = (float)dw064[i];
        }
        finally
        {
            ReturnMesaBuffer(dw064);
            ReturnMesaBuffer(dv64);
            ReturnMesaBuffer(dk64);
            ReturnMesaBuffer(dq64);
            ReturnMesaBuffer(w064);
            ReturnMesaBuffer(v64);
            ReturnMesaBuffer(k64);
            ReturnMesaBuffer(q64);
            ReturnMesaBuffer(dy64);
        }
    }
}
