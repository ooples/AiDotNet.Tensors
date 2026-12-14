// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <inheritdoc/>
    public virtual Tensor<T> TensorLookupTableGemv<T>(
        Tensor<T> input,
        Tensor<byte> packedIndices,
        Tensor<T> codebook,
        Tensor<T> rowScales,
        int outFeatures,
        int inFeatures,
        int vecDim = 1)
    {
        ValidateLookupTableGemv(input, packedIndices, codebook, rowScales, outFeatures, inFeatures, vecDim,
            out int numGroups, out int codebookSize, out bool rank2Input);

        // A training trace records the op as one node whose backward re-runs it under a tape; its output shape comes from
        // the arguments alone. The byte index matrix is read by the closure on every replay, so an edit between steps is
        // seen. An inference trace still refuses it at the host boundary below.
        // Complex has no real adjoint here: refuse a training trace (whose backward re-runs the op under a tape) the way
        // an eager tape refuses it, before a node is recorded. Untraced, untaped complex inference is unaffected.
        if (IsComplexElement<T>())
            GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);

        if (TryRecordCompiledOp(
                "TensorLookupTableGemv",
                new Tensor<T>?[] { input, codebook, rowScales },
                e => e.TensorLookupTableGemv(input, packedIndices, codebook, rowScales, outFeatures, inFeatures, vecDim),
                out var compiledNode))
        {
            return compiledNode;
        }

        GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);

        var outShape = rank2Input ? new[] { 1, outFeatures } : new[] { outFeatures };
        var output = new Tensor<T>(outShape);

        var indicesContig = packedIndices.IsContiguous ? packedIndices : packedIndices.Contiguous();
        using var idxLease = indicesContig.Lease();
        var indices = idxLease.Span;
        ValidateLookupTableIndices(indices, codebookSize);

        var inputContig = input.IsContiguous ? input : input.Contiguous();
        var codebookContig = codebook.IsContiguous ? codebook : codebook.Contiguous();
        var scalesContig = rowScales.IsContiguous ? rowScales : rowScales.Contiguous();

        var outArr = output.GetDataArray();
        if (outArr is float[] outFloat && inputContig is Tensor<float> inputF
            && codebookContig is Tensor<float> codebookF && scalesContig is Tensor<float> scalesF)
        {
            using var inLease = inputF.LeaseReadMemory();
            using var cbLease = codebookF.LeaseReadMemory();
            using var scLease = scalesF.LeaseReadMemory();
            // Each memory starts at its own operand's first element: a view's storage offset is already applied.
            LookupTableGemvFloat(inLease.Memory.Span, indices, cbLease.Memory.Span, scLease.Memory.Span,
                outFloat, outFeatures, inFeatures, numGroups, vecDim);
        }
        else if (outArr is double[] outDouble && inputContig is Tensor<double> inputD
            && codebookContig is Tensor<double> codebookD && scalesContig is Tensor<double> scalesD)
        {
            using var inLease = inputD.LeaseReadMemory();
            using var cbLease = codebookD.LeaseReadMemory();
            using var scLease = scalesD.LeaseReadMemory();
            // Each memory starts at its own operand's first element: a view's storage offset is already applied.
            LookupTableGemvDouble(inLease.Memory.Span, indices, cbLease.Memory.Span, scLease.Memory.Span,
                outDouble, outFeatures, inFeatures, numGroups, vecDim);
        }
        else if (IsLowPrecisionFloat<T>())
        {
            // Float32 products and sums, rounded to T once after the row scale (a Half running sum stops growing at
            // 2048), as TensorVecDot does.
            using var inLease = inputContig.Lease();
            using var cbLease = codebookContig.Lease();
            using var scLease = scalesContig.Lease();
            var outWide = new float[outFeatures];
            LookupTableGemvFloat(WidenToFloat(inLease.Span), indices, WidenToFloat(cbLease.Span),
                WidenToFloat(scLease.Span), outWide, outFeatures, inFeatures, numGroups, vecDim);
            for (int m = 0; m < outFeatures; m++)
                outArr[m] = LowPrecisionFromFloat<T>(outWide[m]);
        }
        else
        {
            using var inLease = inputContig.Lease();
            using var cbLease = codebookContig.Lease();
            using var scLease = scalesContig.Lease();
            LookupTableGemvGeneric(
                inLease.Span, indices, cbLease.Span, scLease.Span,
                outArr.AsSpan(), outFeatures, inFeatures, numGroups, vecDim);
        }

        if (DifferentiableOps.IsRecording<T>())
            RecordLookupTableGemv(output, input, codebook, rowScales, indices.ToArray(), outFeatures, inFeatures, vecDim, numGroups);
        return output;
    }

    [ScalarKernel("Widens a low-precision operand to float once per element.")]
    private static float[] WidenToFloat<T>(ReadOnlySpan<T> source)
    {
        var wide = new float[source.Length];
        for (int i = 0; i < source.Length; i++)
            wide[i] = LowPrecisionToFloat(source[i]);
        return wide;
    }

    /// <summary>
    /// Rejects a codebook index past the codebook, the check every implementation makes before it computes: the device
    /// kernels cannot report it, so the engine makes it on the host for them.
    /// </summary>
    internal static void ValidateLookupTableIndices(ReadOnlySpan<byte> indices, int codebookSize)
    {
        if (codebookSize >= 256) return;
        for (int i = 0; i < indices.Length; i++)
        {
            int idx = indices[i];
            if (idx >= codebookSize)
                throw new ArgumentOutOfRangeException("packedIndices", idx, $"Codebook index {idx} at position {i} is out of range [0, {codebookSize}).");
        }
    }

    /// <summary>
    /// Records a lookup-table GEMV on the active tape: gradients flow to the input, the codebook and the row scales.
    /// <paramref name="indices"/> is a private snapshot, so a later in-place edit of the index tensor cannot change
    /// what backward differentiates.
    /// </summary>
    internal static void RecordLookupTableGemv<T>(
        Tensor<T> output, Tensor<T> input, Tensor<T> codebook, Tensor<T> rowScales, byte[] indices,
        int outFeatures, int inFeatures, int vecDim, int numGroups)
    {
        ThrowIfLookupTableGemvNotDifferentiable<T>();
        DifferentiableOps.RecordIfActive("TensorLookupTableGemv", output, new[] { input, codebook, rowScales },
            LookupTableGemvBackward, new object[] { indices, outFeatures, inFeatures, vecDim, numGroups });
    }

    /// <summary>
    /// The backward is the real adjoint; a complex element type would need the conjugate one, so recording it is refused
    /// before a taped result is returned. Complex inference (no tape, or a NoGradScope) is unaffected.
    /// </summary>
    private static bool IsComplexElement<T>()
        => typeof(T).IsGenericType && typeof(T).GetGenericTypeDefinition() == typeof(LinearAlgebra.Complex<>);

    internal static void ThrowIfLookupTableGemvNotDifferentiable<T>()
    {
        if (IsComplexElement<T>())
            throw new NotSupportedException(
                "TensorLookupTableGemv records real gradients only; run complex inputs under a NoGradScope<T>.");
    }

    // y[m] = s[m] * sum_k cb[idx(m, k / vecDim), k % vecDim] * x[k], so with w = cb[idx(m, t), d] and k = t * vecDim + d:
    // dx[k] = sum_m g[m] s[m] w, dcb[idx(m, t), d] += g[m] s[m] x[k], ds[m] = g[m] * sum_k w x[k]. Accumulated in double,
    // and rounded to T once, so low-precision types do not lose the sums.
    private static void LookupTableGemvBackward<T>(
        Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output, object[] savedState,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        var input = inputs[0];
        var codebook = inputs[1];
        var rowScales = inputs[2];
        var indices = (byte[])savedState[0];
        int outFeatures = (int)savedState[1];
        int inFeatures = (int)savedState[2];
        int vecDim = (int)savedState[3];
        int numGroups = (int)savedState[4];

        bool needInput = DifferentiableOps.IsGradientRequired(input);
        bool needCodebook = DifferentiableOps.IsGradientRequired(codebook);
        bool needScales = DifferentiableOps.IsGradientRequired(rowScales);
        if (!needInput && !needCodebook && !needScales) return;

        if (DifferentiableOps._isBackwardCreateGraph)
        {
            LookupTableGemvBackwardRecorded(gradOutput, input, codebook, rowScales, indices,
                outFeatures, inFeatures, vecDim, numGroups, needInput, needCodebook, needScales, engine, grads);
            return;
        }

        var ops = MathHelper.GetNumericOperations<T>();
        double[] x = ReadAsDoubles(input, ops);
        double[] cb = ReadAsDoubles(codebook, ops);
        double[] s = ReadAsDoubles(rowScales, ops);
        double[] g = ReadAsDoubles(gradOutput, ops);

        double[]? dx = needInput ? new double[inFeatures] : null;
        double[]? dcb = needCodebook ? new double[cb.Length] : null;
        double[]? ds = needScales ? new double[outFeatures] : null;
        for (int m = 0; m < outFeatures; m++)
        {
            double gs = g[m] * s[m];
            double acc = 0.0;
            int rowBase = m * numGroups;
            for (int k = 0; k < inFeatures; k++)
            {
                int t = k / vecDim;
                int cbIdx = indices[rowBase + t] * vecDim + (k - t * vecDim);
                double w = cb[cbIdx];
                acc += w * x[k];
                if (dx is not null) dx[k] += gs * w;
                if (dcb is not null) dcb[cbIdx] += gs * x[k];
            }
            if (ds is not null) ds[m] = g[m] * acc;
        }

        if (dx is not null) DifferentiableOps.AccumulateGrad(grads, input, FromDoubles(dx, input._shape, ops), engine);
        if (dcb is not null) DifferentiableOps.AccumulateGrad(grads, codebook, FromDoubles(dcb, codebook._shape, ops), engine);
        if (ds is not null) DifferentiableOps.AccumulateGrad(grads, rowScales, FromDoubles(ds, rowScales._shape, ops), engine);
    }

    /// <summary>The most decoded weights one tile of the recorded backward materializes (4 Mi elements).</summary>
    internal const int LookupTableGemvBackwardTileElements = 1 << 22;

    // The same adjoint as engine ops, so a createGraph backward records how each gradient depends on the operands and the
    // upstream gradient (a second derivative needs that path). With W[m, k] = cb[idx(m, k / vecDim), k % vecDim]:
    // dx = (g * s) W, ds = g * (W x) and dcb[c, d] = sum over (m, t) with idx(m, t) = c of (g * s)[m] x[t * vecDim + d].
    // Every gradient element comes out of ONE reduction (a matmul or a scatter, both of which sum low-precision types in
    // float), so a Half or BFloat16 gradient is rounded once, not once per tile or per product:
    //   dx goes in COLUMN tiles of W: each dx[k] is a whole column, summed over every row in one matmul;
    //   ds goes in ROW tiles of W: each ds[m] is a whole row;
    //   dcb never forms the products (g * s)[m] x[k], which can overflow T before they cancel: the scales are first
    //   scattered by code, A[c, t] = sum over m with idx(m, t) = c of (g * s)[m], and dcb = A X with X = x as
    //   [groups, vecDim], one matmul.
    // No tile holds more than LookupTableGemvBackwardTileElements decoded weights, so W is never expanded whole.
    private static void LookupTableGemvBackwardRecorded<T>(
        Tensor<T> gradOutput, Tensor<T> input, Tensor<T> codebook, Tensor<T> rowScales, byte[] indices,
        int outFeatures, int inFeatures, int vecDim, int numGroups,
        bool needInput, bool needCodebook, bool needScales,
        IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        int codebookLength = codebook.Length;
        int codebookSize = codebookLength / vecDim;
        var codebookFlat = engine.Reshape(codebook, new[] { codebookLength });
        var x = engine.Reshape(input, new[] { inFeatures });
        var g = engine.Reshape(gradOutput, new[] { outFeatures });
        var gs = engine.TensorMultiply(g, rowScales);

        if (needInput)
        {
            int tileColumns = Math.Max(1, Math.Min(inFeatures, LookupTableGemvBackwardTileElements / outFeatures));
            var gsRow = engine.Reshape(gs, new[] { 1, outFeatures });
            var dxTiles = new List<Tensor<T>>();
            for (int start = 0; start < inFeatures; start += tileColumns)
            {
                int columns = Math.Min(tileColumns, inFeatures - start);
                var weights = GatherLookupWeights(engine, codebookFlat, indices, 0, outFeatures, start, columns,
                    numGroups, vecDim);
                dxTiles.Add(engine.Reshape(engine.TensorMatMul(gsRow, weights), new[] { columns }));
            }
            var dx = dxTiles.Count == 1 ? dxTiles[0] : engine.TensorConcatenate(dxTiles.ToArray(), 0);
            DifferentiableOps.AccumulateGrad(grads, input, engine.Reshape(dx, (int[])input._shape.Clone()), engine);
        }

        if (needScales)
        {
            int tileRows = Math.Max(1, Math.Min(outFeatures, LookupTableGemvBackwardTileElements / inFeatures));
            var xColumn = engine.Reshape(x, new[] { inFeatures, 1 });
            var dsTiles = new List<Tensor<T>>();
            for (int start = 0; start < outFeatures; start += tileRows)
            {
                int rows = Math.Min(tileRows, outFeatures - start);
                var weights = GatherLookupWeights(engine, codebookFlat, indices, start, rows, 0, inFeatures,
                    numGroups, vecDim);
                var wx = engine.Reshape(engine.TensorMatMul(weights, xColumn), new[] { rows });
                var gTile = rows == outFeatures ? g : engine.TensorNarrow(g, 0, start, rows);
                dsTiles.Add(engine.TensorMultiply(gTile, wx));
            }
            var ds = dsTiles.Count == 1 ? dsTiles[0] : engine.TensorConcatenate(dsTiles.ToArray(), 0);
            DifferentiableOps.AccumulateGrad(grads, rowScales, ds, engine);
        }

        if (needCodebook)
        {
            // One entry per stored index: (m, t) -> the row it scales and the (code, group) slot it lands in.
            int pairs = outFeatures * numGroups;
            var rowOf = new int[pairs];
            var slotOf = new int[pairs];
            for (int m = 0; m < outFeatures; m++)
            {
                int rowBase = m * numGroups;
                for (int t = 0; t < numGroups; t++)
                {
                    rowOf[rowBase + t] = m;
                    slotOf[rowBase + t] = indices[rowBase + t] * numGroups + t;
                }
            }
            var scalesPerPair = engine.TensorTake(gs, new Tensor<int>(rowOf, new[] { pairs }));
            var byCode = engine.TensorIndexAdd(new Tensor<T>(new[] { codebookSize * numGroups }), 0,
                new Tensor<int>(slotOf, new[] { pairs }), scalesPerPair);
            // The last group may be partial (inFeatures not a multiple of vecDim): its missing inputs are zeros.
            int padded = numGroups * vecDim;
            var xGroups = padded == inFeatures ? x
                : engine.TensorConcatenate(new[] { x, new Tensor<T>(new[] { padded - inFeatures }) }, 0);
            var dcb = engine.TensorMatMul(engine.Reshape(byCode, new[] { codebookSize, numGroups }),
                engine.Reshape(xGroups, new[] { numGroups, vecDim }));
            DifferentiableOps.AccumulateGrad(grads, codebook, engine.Reshape(dcb, (int[])codebook._shape.Clone()), engine);
        }
    }

    // W[firstRow .. firstRow + rows, firstColumn .. firstColumn + columns], gathered from the codebook by a recorded take.
    private static Tensor<T> GatherLookupWeights<T>(IEngine engine, Tensor<T> codebookFlat, byte[] indices,
        int firstRow, int rows, int firstColumn, int columns, int numGroups, int vecDim)
    {
        var gather = new int[rows * columns];
        for (int r = 0; r < rows; r++)
        {
            int rowBase = (firstRow + r) * numGroups;
            for (int c = 0; c < columns; c++)
            {
                int k = firstColumn + c;
                int t = k / vecDim;
                gather[r * columns + c] = indices[rowBase + t] * vecDim + (k - t * vecDim);
            }
        }
        return engine.Reshape(engine.TensorTake(codebookFlat, new Tensor<int>(gather, new[] { gather.Length })),
            new[] { rows, columns });
    }

    [ScalarKernel("Backward of a small decode GEMV, widened to double once per element so every T sums exactly alike.")]
    private static double[] ReadAsDoubles<T>(Tensor<T> tensor, Interfaces.INumericOperations<T> ops)
    {
        var contig = tensor.IsContiguous ? tensor : tensor.Contiguous();
        using var lease = contig.Lease();
        var span = lease.Span;
        var values = new double[span.Length];
        for (int i = 0; i < span.Length; i++)
            values[i] = ops.ToDouble(span[i]);
        return values;
    }

    [ScalarKernel("Narrows each double gradient back to T once.")]
    private static Tensor<T> FromDoubles<T>(double[] values, int[] shape, Interfaces.INumericOperations<T> ops)
    {
        var data = new T[values.Length];
        for (int i = 0; i < values.Length; i++)
            data[i] = ops.FromDouble(values[i]);
        return new Tensor<T>(data, (int[])shape.Clone());
    }

    internal static void ValidateLookupTableGemv<T>(
        Tensor<T> input,
        Tensor<byte> packedIndices,
        Tensor<T> codebook,
        Tensor<T> rowScales,
        int outFeatures,
        int inFeatures,
        int vecDim,
        out int numGroups,
        out int codebookSize,
        out bool rank2Input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (packedIndices is null) throw new ArgumentNullException(nameof(packedIndices));
        if (codebook is null) throw new ArgumentNullException(nameof(codebook));
        if (rowScales is null) throw new ArgumentNullException(nameof(rowScales));
        if (outFeatures < 1) throw new ArgumentOutOfRangeException(nameof(outFeatures), outFeatures, "outFeatures must be >= 1.");
        if (inFeatures < 1) throw new ArgumentOutOfRangeException(nameof(inFeatures), inFeatures, "inFeatures must be >= 1.");
        if (vecDim < 1) throw new ArgumentOutOfRangeException(nameof(vecDim), vecDim, "vecDim must be >= 1.");

        if (input.Rank == 1)
        {
            if (input._shape[0] != inFeatures)
                throw new ArgumentException($"Input shape [{input._shape[0]}] does not match inFeatures ({inFeatures}).", nameof(input));
            rank2Input = false;
        }
        else if (input.Rank == 2)
        {
            if (input._shape[0] != 1 || input._shape[1] != inFeatures)
                throw new ArgumentException($"2D input must have shape [1, {inFeatures}], got [{input._shape[0]}, {input._shape[1]}].", nameof(input));
            rank2Input = true;
        }
        else
        {
            throw new ArgumentException($"Input must have rank 1 or 2, got rank {input.Rank}.", nameof(input));
        }

        numGroups = checked((inFeatures + vecDim - 1) / vecDim);
        if (packedIndices.Rank != 2 || packedIndices._shape[0] != outFeatures || packedIndices._shape[1] != numGroups)
        {
            throw new ArgumentException(
                $"packedIndices must have shape [{outFeatures}, {numGroups}], got rank {packedIndices.Rank}.",
                nameof(packedIndices));
        }

        if (codebook.Rank == 2)
        {
            if (codebook._shape[1] != vecDim)
                throw new ArgumentException($"codebook second dimension ({codebook._shape[1]}) must equal vecDim ({vecDim}).", nameof(codebook));
            codebookSize = codebook._shape[0];
        }
        else if (codebook.Rank == 1 && vecDim == 1)
        {
            codebookSize = codebook._shape[0];
        }
        else
        {
            throw new ArgumentException($"codebook must have shape [codebookSize, {vecDim}].", nameof(codebook));
        }

        if (codebookSize < 1 || codebookSize > 256)
            throw new ArgumentOutOfRangeException(nameof(codebook), codebookSize, "codebookSize must be in [1, 256].");

        if (rowScales.Rank != 1 || rowScales._shape[0] != outFeatures)
            throw new ArgumentException($"rowScales must have shape [{outFeatures}].", nameof(rowScales));
    }

    // The indices were validated against the codebook before any kernel runs.
    private static void LookupTableGemvFloat(
        ReadOnlySpan<float> input,
        ReadOnlySpan<byte> packedIndices,
        ReadOnlySpan<float> codebook,
        ReadOnlySpan<float> rowScales,
        float[] output,
        int outFeatures, int inFeatures, int numGroups, int vecDim)
    {
        int fullGroups = inFeatures / vecDim;
        for (int m = 0; m < outFeatures; m++)
        {
            float acc = 0f;
            int rowBase = m * numGroups;
            for (int t = 0; t < fullGroups; t++)
            {
                int cbBase = packedIndices[rowBase + t] * vecDim;
                int kBase = t * vecDim;
                for (int d = 0; d < vecDim; d++)
                    acc += codebook[cbBase + d] * input[kBase + d];
            }
            if (fullGroups < numGroups)
            {
                int cbBase = packedIndices[rowBase + fullGroups] * vecDim;
                int kStart = fullGroups * vecDim;
                int tail = inFeatures - kStart;
                int kBase = kStart;
                for (int d = 0; d < tail; d++)
                    acc += codebook[cbBase + d] * input[kBase + d];
            }
            output[m] = acc * rowScales[m];
        }
    }

    private static void LookupTableGemvDouble(
        ReadOnlySpan<double> input,
        ReadOnlySpan<byte> packedIndices,
        ReadOnlySpan<double> codebook,
        ReadOnlySpan<double> rowScales,
        double[] output,
        int outFeatures, int inFeatures, int numGroups, int vecDim)
    {
        int fullGroups = inFeatures / vecDim;
        for (int m = 0; m < outFeatures; m++)
        {
            double acc = 0.0;
            int rowBase = m * numGroups;
            for (int t = 0; t < fullGroups; t++)
            {
                int cbBase = packedIndices[rowBase + t] * vecDim;
                int kBase = t * vecDim;
                for (int d = 0; d < vecDim; d++)
                    acc += codebook[cbBase + d] * input[kBase + d];
            }
            if (fullGroups < numGroups)
            {
                int cbBase = packedIndices[rowBase + fullGroups] * vecDim;
                int kStart = fullGroups * vecDim;
                int tail = inFeatures - kStart;
                int kBase = kStart;
                for (int d = 0; d < tail; d++)
                    acc += codebook[cbBase + d] * input[kBase + d];
            }
            output[m] = acc * rowScales[m];
        }
    }

    [ScalarKernel("Generic fallback for T other than float, double, Half and BFloat16, which use the specialized loops.")]
    private static void LookupTableGemvGeneric<T>(
        ReadOnlySpan<T> input,
        ReadOnlySpan<byte> packedIndices,
        ReadOnlySpan<T> codebook,
        ReadOnlySpan<T> rowScales,
        Span<T> output,
        int outFeatures, int inFeatures, int numGroups, int vecDim)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int fullGroups = inFeatures / vecDim;
        for (int m = 0; m < outFeatures; m++)
        {
            T acc = ops.Zero;
            int rowBase = m * numGroups;
            for (int t = 0; t < fullGroups; t++)
            {
                int cbBase = packedIndices[rowBase + t] * vecDim;
                int kBase = t * vecDim;
                for (int d = 0; d < vecDim; d++)
                    acc = ops.Add(acc, ops.Multiply(codebook[cbBase + d], input[kBase + d]));
            }
            if (fullGroups < numGroups)
            {
                int cbBase = packedIndices[rowBase + fullGroups] * vecDim;
                int kStart = fullGroups * vecDim;
                int tail = inFeatures - kStart;
                for (int d = 0; d < tail; d++)
                    acc = ops.Add(acc, ops.Multiply(codebook[cbBase + d], input[kStart + d]));
            }
            output[m] = ops.Multiply(acc, rowScales[m]);
        }
    }
}
