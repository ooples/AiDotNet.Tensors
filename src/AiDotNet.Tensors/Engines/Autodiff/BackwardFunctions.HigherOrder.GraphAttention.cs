// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Buffers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

internal static partial class BackwardFunctions<T>
{
    /// <summary>
    /// Sparse graph attention (CpuEngine.GraphAttentionCsr) as recorded ops, for its create-graph backward: the fused
    /// kernels are first order. Gathers and the per-row sums are <see cref="SparseMap"/>s over the CSR pattern. The
    /// softmax's max shift, the LeakyReLU slope pattern and the dropout keep mask enter as constants: the shift cancels in
    /// the softmax, and the slope and mask are piecewise constant in the inputs, so every derivative is exact (a.e.).
    /// </summary>
    internal static Tensor<T> GraphAttentionCsrRecorded(IEngine e, Tensor<T> transformed, Tensor<T> attention,
        CsrGraph graph, double slope, double rate, uint seed)
    {
        int heads = attention._shape[0], features = attention._shape[1] / 2;
        int n = graph.NodeCount, edges = graph.EdgeCount;
        int rows = transformed.Length / (heads * features);
        int batch = rows / n;
        long edgeCount = (long)batch * edges;
        if (edgeCount > int.MaxValue / heads / features)
            throw new NotSupportedException("The recorded CSR edge-feature map exceeds the maximum array length.");
        int be = (int)edgeCount;
        var rowPtr = graph.RowOffsets;
        var col = graph.Columns;
        var rowOf = graph.EdgeRows;

        // Attention halves [1, H, F] gathered from attention [H, 2F].
        int hfCount = heads * features;
        int twoFeatures = 2 * features;
        var selfFrom = new int[hfCount];
        var neighFrom = new int[hfCount];
        var identity = new int[hfCount];
        for (int h = 0; h < heads; h++)
        {
            int dstBase = h * features;
            int srcBase = h * twoFeatures;
            for (int f = 0; f < features; f++)
            {
                int k = dstBase + f;
                identity[k] = k;
                selfFrom[k] = srcBase + f;
                neighFrom[k] = srcBase + features + f;
            }
        }
        var hf = new[] { rows, heads, features };
        var oneHf = new[] { 1, heads, features };
        var axis2 = new[] { 2 };
        var wh = e.Reshape(transformed, hf);
        var aSelf = e.TensorBroadcastTo(SparseMap(attention, oneHf, identity, selfFrom, null), hf);
        var aNeigh = e.TensorBroadcastTo(SparseMap(attention, oneHf, identity, neighFrom, null), hf);
        var sSelf = e.ReduceSum(e.TensorMultiply(wh, aSelf), axis2, keepDims: false);   // [rows, H]
        var sNeigh = e.ReduceSum(e.TensorMultiply(wh, aNeigh), axis2, keepDims: false);

        // Per edge (b, k) and head: the source row's and the neighbour's score.
        int beHeads = be * heads;
        var edgeTo = new int[beHeads];
        var rowFrom = new int[beHeads];
        var colFrom = new int[beHeads];
        for (int b = 0; b < batch; b++)
        {
            int batchEdgeBase = b * edges;
            int batchNodeBase = b * n;
            for (int k = 0; k < edges; k++)
            {
                int tBase = (batchEdgeBase + k) * heads;
                int rowBase = (batchNodeBase + rowOf[k]) * heads;
                int colBase = (batchNodeBase + col[k]) * heads;
                for (int h = 0; h < heads; h++)
                {
                    int t = tBase + h;
                    edgeTo[t] = t;
                    rowFrom[t] = rowBase + h;
                    colFrom[t] = colBase + h;
                }
            }
        }
        var eh = new[] { be, heads };
        var z = e.TensorAdd(SparseMap(sSelf, eh, edgeTo, rowFrom, null), SparseMap(sNeigh, eh, edgeTo, colFrom, null));

        // LeakyReLU, the row max shift and the dropout scale as constants of this forward.
        var scores = CpuEngine.GraphAttentionScores(RoIAlignPlan.ToDoubles(transformed), RoIAlignPlan.ToDoubles(attention), rows, heads, features);
        var leakPool = ArrayPool<double>.Shared.Rent(beHeads);
        var evPool = ArrayPool<double>.Shared.Rent(beHeads);
        var keepPool = ArrayPool<double>.Shared.Rent(beHeads);
        Tensor<T> leaky, centered, ex, rowSum, alpha, coef;
        try
        {
            var scoresSelf = scores.Self;
            var scoresNeigh = scores.Neigh;
            for (int t = 0; t < beHeads; t++)
            {
                double logit = scoresSelf[rowFrom[t]] + scoresNeigh[colFrom[t]];
                double l = logit > 0 ? 1.0 : slope;
                leakPool[t] = l;
                evPool[t] = logit * l;
            }
            double scale = rate > 0 ? 1.0 / (1.0 - rate) : 1.0;
            for (int b = 0; b < batch; b++)
            {
                int batchEdgeBase = b * edges;
                for (int i = 0; i < n; i++)
                {
                    int start = rowPtr[i], end = rowPtr[i + 1];
                    for (int h = 0; h < heads; h++)
                    {
                        double max = double.NegativeInfinity;
                        for (int k = start; k < end; k++)
                        {
                            double v = evPool[(batchEdgeBase + k) * heads + h];
                            if (v > max) max = v;
                        }
                        for (int k = start; k < end; k++)
                        {
                            int t = (batchEdgeBase + k) * heads + h;
                            evPool[t] -= max;
                            keepPool[t] = rate > 0 && CpuEngine.GraphAttentionUniform(seed, (uint)t) < rate
                                ? 0.0 : scale;
                        }
                    }
                }
            }
            leaky = e.TensorMultiply(z, FromDoubleSlice(leakPool, beHeads, eh));
            // Round after the max shift, as in the fused forward. The row shift cancels in softmax.
            centered = FromDoubleSlice(evPool, beHeads, eh);
            DifferentiableOps.RecordUnary("GraphAttentionCenteredScores", centered, leaky, StraightThroughBackward);
            ex = e.TensorExp(centered);
            rowSum = SparseMap(ex, new[] { rows, heads }, rowFrom, edgeTo, null);
            alpha = e.TensorDivide(ex, SparseMap(rowSum, eh, edgeTo, rowFrom, null));
            coef = e.TensorMultiply(alpha, FromDoubleSlice(keepPool, beHeads, eh));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(leakPool);
            ArrayPool<double>.Shared.Return(evPool);
            ArrayPool<double>.Shared.Return(keepPool);
        }

        // Messages: coef[b, k, h] * wh[b, col[k], h, :], summed into row (b, rowOf[k]).
        int msgLen = beHeads * features;
        var msgTo = new int[msgLen];
        var msgFrom = new int[msgLen];
        var outTo = new int[msgLen];
        for (int t = 0; t < beHeads; t++)
        {
            int mBase = t * features;
            int fromBase = colFrom[t] * features;
            int outBase = rowFrom[t] * features;
            for (int f = 0; f < features; f++)
            {
                int m = mBase + f;
                msgTo[m] = m;
                msgFrom[m] = fromBase + f;
                outTo[m] = outBase + f;
            }
        }
        var ehf = new[] { be, heads, features };
        var neighbours = SparseMap(wh, ehf, msgTo, msgFrom, null);
        var weighted = e.TensorMultiply(neighbours, e.TensorBroadcastTo(e.Reshape(coef, new[] { be, heads, 1 }), ehf));
        var output = SparseMap(weighted, hf, outTo, msgTo, null);
        return e.Reshape(output, (int[])transformed._shape.Clone());
    }

    [Helpers.ScalarKernel("Generic fallback for non-float/double T after specialized fast paths.")]
    private static Tensor<T> FromDoubleSlice(double[] values, int count, int[] shape)
    {
        var data = new T[count];
        if (typeof(T) == typeof(float))
        {
            var dst = (float[])(object)data;
            for (int i = 0; i < count; i++) dst[i] = (float)values[i];
        }
        else if (typeof(T) == typeof(double))
        {
            Buffer.BlockCopy(values, 0, (double[])(object)data, 0, count * sizeof(double));
        }
        else
        {
            var ops = Helpers.MathHelper.GetNumericOperations<T>();
            for (int i = 0; i < count; i++) data[i] = ops.FromDouble(values[i]);
        }
        return new Tensor<T>(data, (int[])shape.Clone());
    }
}
