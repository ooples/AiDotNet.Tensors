using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// One decode position of the gated delta rule (Yang et al., Gated Delta Networks), per state row r, under the scan's
// GatedDeltaRule: with k' = c k, pred = d S k', delta = beta (v - pred), S <- alpha S + delta k'^T, o = S q, where
// Standard (the paper) has c = 1, d = alpha and ScaledKeys has c = 1/sqrt(Dk), d = 1 (S read before the decay). The
// state is updated in place, so a compiled decode plan keeps it in one persistent buffer (no state copy per token).
public partial class CpuEngine
{
    /// <inheritdoc />
    public virtual Tensor<T> GatedDeltaNetStep<T>(Tensor<T> state, Tensor<T> query, Tensor<T> key, Tensor<T> value,
        Tensor<T> alpha, Tensor<T> beta, GatedDeltaRule rule)
    {
        var (rows, dv, dk) = ValidateGatedDeltaNetStep(state, query, key, value, alpha, beta, rule);
        if (GraphMode.IsActive && GraphMode.Current is { } scope)
        {
            scope.BindEngineIfUnset(this);
            var (cs, cq, ck, cv, ca, cb, cr) = (state, query, key, value, alpha, beta, rule);
            // One node computes the output and writes the state in place; the state's next producer is that write.
            return scope.RecordVariadicWritingInPlace(LazyNodeType.Custom, "GatedDeltaNetStep",
                new[] { state, query, key, value, alpha, beta }, new[] { rows, dv }, state,
                (eng, output) => DirectGpuTensorEngine.CopyResultInto(eng, eng.GatedDeltaNetStep(cs, cq, ck, cv, ca, cb, cr), output));
        }
        // The typed kernels write the state while still reading the other operands, so an operand that shares the
        // state's storage would see half-updated values: those calls take the host path, which commits state last.
        if (this is not DirectGpuTensorEngine && !DifferentiableOps.IsRecording<T>()
            && (typeof(T) == typeof(float) || typeof(T) == typeof(double))
            && !state.SharesStorageWith(query) && !state.SharesStorageWith(key) && !state.SharesStorageWith(value)
            && !state.SharesStorageWith(alpha) && !state.SharesStorageWith(beta))
        {
            var output = typeof(T) == typeof(float)
                ? GatedDeltaNetStepFastFloat(state, query, key, value, alpha, beta, rule, rows, dv, dk)
                : GatedDeltaNetStepFastDouble(state, query, key, value, alpha, beta, rule, rows, dv, dk);
            // AsWritableSpan does not bump the version; a tape that captured the state must see this in-place write.
            state.IncrementVersion();
            return output;
        }
        return GatedDeltaNetStepHost(state, query, key, value, alpha, beta, rule, rows, dv, dk);
    }

    private static Tensor<T> GatedDeltaNetStepFastFloat<T>(Tensor<T> state, Tensor<T> query, Tensor<T> key, Tensor<T> value,
        Tensor<T> alpha, Tensor<T> beta, GatedDeltaRule rule, int rows, int dv, int dk)
    {
        var (keyScaleD, decayFirst) = GatedDeltaRuleTerms(rule, dk);
        float keyScale = (float)keyScaleD;
        bool scaleKeys = keyScale != 1f;

        var qContig = query.IsContiguous ? query : query.Contiguous();
        var kContig = key.IsContiguous ? key : key.Contiguous();
        var vContig = value.IsContiguous ? value : value.Contiguous();
        var aContig = alpha.IsContiguous ? alpha : alpha.Contiguous();
        var bContig = beta.IsContiguous ? beta : beta.Contiguous();

        var output = new Tensor<T>(new[] { rows, dv });
        if (rows == 0 || dv == 0) return output;

        var sSpan = state.AsWritableSpan();
        var qSpan = qContig.AsSpan();
        var kSpan = kContig.AsSpan();
        var vSpan = vContig.AsSpan();
        var aSpan = aContig.AsSpan();
        var bSpan = bContig.AsSpan();
        var oSpan = output.AsWritableSpan();

        ref float pS = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sSpan));
        ref float pQ = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(qSpan));
        ref float pK = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(kSpan));
        ref float pV = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vSpan));
        ref float pA = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(aSpan));
        ref float pB = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bSpan));
        ref float pO = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(oSpan));

        int stateStride = dv * dk;
        for (int r = 0; r < rows; r++)
        {
            float aVal = Unsafe.Add(ref pA, r);
            float bVal = Unsafe.Add(ref pB, r);
            int kBase = r * dk;
            int vBase = r * dv;
            int sBase = r * stateStride;

            for (int i = 0; i < dv; i++)
            {
                int rowOff = sBase + i * dk;
                float pred = 0f;
                if (scaleKeys)
                {
                    for (int j = 0; j < dk; j++)
                        pred += Unsafe.Add(ref pS, rowOff + j) * (Unsafe.Add(ref pK, kBase + j) * keyScale);
                }
                else
                {
                    for (int j = 0; j < dk; j++)
                        pred += Unsafe.Add(ref pS, rowOff + j) * Unsafe.Add(ref pK, kBase + j);
                }
                if (decayFirst) pred *= aVal;
                float delta = (Unsafe.Add(ref pV, vBase + i) - pred) * bVal;

                float oAcc = 0f;
                if (scaleKeys)
                {
                    for (int j = 0; j < dk; j++)
                    {
                        float sNew = Unsafe.Add(ref pS, rowOff + j) * aVal + delta * (Unsafe.Add(ref pK, kBase + j) * keyScale);
                        Unsafe.Add(ref pS, rowOff + j) = sNew;
                        oAcc += sNew * Unsafe.Add(ref pQ, kBase + j);
                    }
                }
                else
                {
                    for (int j = 0; j < dk; j++)
                    {
                        float sNew = Unsafe.Add(ref pS, rowOff + j) * aVal + delta * Unsafe.Add(ref pK, kBase + j);
                        Unsafe.Add(ref pS, rowOff + j) = sNew;
                        oAcc += sNew * Unsafe.Add(ref pQ, kBase + j);
                    }
                }
                Unsafe.Add(ref pO, vBase + i) = oAcc;
            }
        }
        return output;
    }

    private static Tensor<T> GatedDeltaNetStepFastDouble<T>(Tensor<T> state, Tensor<T> query, Tensor<T> key, Tensor<T> value,
        Tensor<T> alpha, Tensor<T> beta, GatedDeltaRule rule, int rows, int dv, int dk)
    {
        var (keyScale, decayFirst) = GatedDeltaRuleTerms(rule, dk);
        bool scaleKeys = keyScale != 1.0;

        var qContig = query.IsContiguous ? query : query.Contiguous();
        var kContig = key.IsContiguous ? key : key.Contiguous();
        var vContig = value.IsContiguous ? value : value.Contiguous();
        var aContig = alpha.IsContiguous ? alpha : alpha.Contiguous();
        var bContig = beta.IsContiguous ? beta : beta.Contiguous();

        var output = new Tensor<T>(new[] { rows, dv });
        if (rows == 0 || dv == 0) return output;

        var sSpan = state.AsWritableSpan();
        var qSpan = qContig.AsSpan();
        var kSpan = kContig.AsSpan();
        var vSpan = vContig.AsSpan();
        var aSpan = aContig.AsSpan();
        var bSpan = bContig.AsSpan();
        var oSpan = output.AsWritableSpan();

        ref double pS = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sSpan));
        ref double pQ = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(qSpan));
        ref double pK = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(kSpan));
        ref double pV = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vSpan));
        ref double pA = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(aSpan));
        ref double pB = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bSpan));
        ref double pO = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(oSpan));

        int stateStride = dv * dk;
        for (int r = 0; r < rows; r++)
        {
            double aVal = Unsafe.Add(ref pA, r);
            double bVal = Unsafe.Add(ref pB, r);
            int kBase = r * dk;
            int vBase = r * dv;
            int sBase = r * stateStride;

            for (int i = 0; i < dv; i++)
            {
                int rowOff = sBase + i * dk;
                double pred = 0.0;
                if (scaleKeys)
                {
                    for (int j = 0; j < dk; j++)
                        pred += Unsafe.Add(ref pS, rowOff + j) * (Unsafe.Add(ref pK, kBase + j) * keyScale);
                }
                else
                {
                    for (int j = 0; j < dk; j++)
                        pred += Unsafe.Add(ref pS, rowOff + j) * Unsafe.Add(ref pK, kBase + j);
                }
                if (decayFirst) pred *= aVal;
                double delta = (Unsafe.Add(ref pV, vBase + i) - pred) * bVal;

                double oAcc = 0.0;
                if (scaleKeys)
                {
                    for (int j = 0; j < dk; j++)
                    {
                        double sNew = Unsafe.Add(ref pS, rowOff + j) * aVal + delta * (Unsafe.Add(ref pK, kBase + j) * keyScale);
                        Unsafe.Add(ref pS, rowOff + j) = sNew;
                        oAcc += sNew * Unsafe.Add(ref pQ, kBase + j);
                    }
                }
                else
                {
                    for (int j = 0; j < dk; j++)
                    {
                        double sNew = Unsafe.Add(ref pS, rowOff + j) * aVal + delta * Unsafe.Add(ref pK, kBase + j);
                        Unsafe.Add(ref pS, rowOff + j) = sNew;
                        oAcc += sNew * Unsafe.Add(ref pQ, kBase + j);
                    }
                }
                Unsafe.Add(ref pO, vBase + i) = oAcc;
            }
        }
        return output;
    }

    /// <summary>
    /// The composed implementation of <see cref="GatedDeltaNetStep{T}"/> from this engine's ops (the reference, and the
    /// fallback of device engines without the fused kernel): the same products the delta rule's definition names.
    /// </summary>
    private protected Tensor<T> GatedDeltaNetStepHost<T>(Tensor<T> state, Tensor<T> query, Tensor<T> key, Tensor<T> value,
        Tensor<T> alpha, Tensor<T> beta, GatedDeltaRule rule, int rows, int dv, int dk)
    {
        var (keyScale, decayFirst) = GatedDeltaRuleTerms(rule, dk);
        var scaledKey = keyScale.Equals(1.0) ? key : TensorMultiplyScalar(key, MathHelper.GetNumericOperations<T>().FromDouble(keyScale));
        var a = Reshape(alpha, new[] { rows, 1, 1 });
        var pred = BatchMatMul(state, Reshape(scaledKey, new[] { rows, dk, 1 }));                 // S k'  [rows, dv, 1]
        if (decayFirst) pred = TensorMultiply(pred, a);                                           // alpha S k'
        var delta = TensorMultiply(TensorSubtract(Reshape(value, new[] { rows, dv, 1 }), pred), Reshape(beta, new[] { rows, 1, 1 }));
        var next = TensorAdd(TensorMultiply(state, a),
            BatchMatMul(delta, Reshape(scaledKey, new[] { rows, 1, dk })));                      // alpha S + delta k'^T
        var o = Reshape(BatchMatMul(next, Reshape(query, new[] { rows, dk, 1 })), new[] { rows, dv });
        WriteStepStateInPlace(state, next);
        return o;
    }

    /// <summary>
    /// Writes a decode step's new state into <paramref name="state"/>'s own storage (the in-place contract of the step
    /// ops). The host engine copies the values; a device engine overrides it to copy on the device, so a state computed
    /// there is never downloaded just to be written back.
    /// </summary>
    private protected virtual void WriteStepStateInPlace<T>(Tensor<T> state, Tensor<T> next)
        => ((Compilation.ISignatureTensor)state).CopyLeafFrom(next);

    private protected static (int Rows, int Dv, int Dk) ValidateGatedDeltaNetStep<T>(Tensor<T> state, Tensor<T> query,
        Tensor<T> key, Tensor<T> value, Tensor<T> alpha, Tensor<T> beta, GatedDeltaRule rule)
    {
        if (rule is not (GatedDeltaRule.ScaledKeys or GatedDeltaRule.Standard))
            throw new ArgumentOutOfRangeException(nameof(rule), rule, "Unknown GatedDeltaRule.");
        if (state is null) throw new ArgumentNullException(nameof(state));
        if (query is null) throw new ArgumentNullException(nameof(query));
        if (key is null) throw new ArgumentNullException(nameof(key));
        if (value is null) throw new ArgumentNullException(nameof(value));
        if (alpha is null) throw new ArgumentNullException(nameof(alpha));
        if (beta is null) throw new ArgumentNullException(nameof(beta));
        if (state.Rank != 3) throw new ArgumentException("state must be [rows, valueDim, keyDim].", nameof(state));
        if (!state.IsContiguous) throw new ArgumentException("state is updated in place and must be contiguous.", nameof(state));
        int rows = state.Shape[0], dv = state.Shape[1], dk = state.Shape[2];
        // q, k are [..., keyDim] and v [..., valueDim] with one shared leading shape that flattens to the rows, so a
        // transposed [keyDim, rows] query (same length) is rejected instead of being read as [rows, keyDim].
        var lead = RowLeadingShape(query, dk, rows, nameof(query), "keyDim");
        if (!LeadingShapeEquals(key, dk, lead)) throw new ArgumentException(
            $"key must be [{string.Join(", ", lead)}, {dk}] like query; got [{string.Join(", ", key.Shape.ToArray())}].", nameof(key));
        if (!LeadingShapeEquals(value, dv, lead)) throw new ArgumentException(
            $"value must be [{string.Join(", ", lead)}, {dv}] (query's leading shape, valueDim last); got [{string.Join(", ", value.Shape.ToArray())}].", nameof(value));
        ValidateRowGate(alpha, rows, lead, nameof(alpha));
        ValidateRowGate(beta, rows, lead, nameof(beta));
        return (rows, dv, dk);
    }

    // The leading shape of a [..., width] per-row tensor whose leading dimensions flatten to rows.
    private static int[] RowLeadingShape<T>(Tensor<T> x, int width, int rows, string name, string widthName)
    {
        if (x.Rank < 1 || x.Shape[x.Rank - 1] != width || x.Length != (long)rows * width)
            throw new ArgumentException(
                $"{name} must be [rows, {widthName}] = [{rows}, {width}] (or [..., {width}] with leading dimensions multiplying to {rows}); got [{string.Join(", ", x.Shape.ToArray())}].", name);
        var lead = new int[x.Rank - 1];
        for (int i = 0; i < lead.Length; i++) lead[i] = x.Shape[i];
        return lead;
    }

    private static bool LeadingShapeEquals<T>(Tensor<T> x, int width, int[] lead)
    {
        if (x.Rank != lead.Length + 1 || x.Shape[x.Rank - 1] != width) return false;
        for (int i = 0; i < lead.Length; i++) if (x.Shape[i] != lead[i]) return false;
        return true;
    }

    // A per-row gate is [rows], the query's leading shape, or either with a trailing singleton dimension.
    private static void ValidateRowGate<T>(Tensor<T> g, int rows, int[] lead, string name)
    {
        // The whole shape first, then the shape with one trailing singleton removed: a lead that itself ends in 1
        // ([2, 3, 1]) must match as it stands, not have that dimension taken for the optional one.
        bool Matches(int rank, int[] expected)
        {
            if (rank != expected.Length) return false;
            for (int i = 0; i < rank; i++) if (g.Shape[i] != expected[i]) return false;
            return true;
        }

        bool trailingOne = g.Rank > 1 && g.Shape[g.Rank - 1] == 1;
        var flatShape = new[] { rows };
        bool flat = Matches(g.Rank, flatShape) || (trailingOne && Matches(g.Rank - 1, flatShape));
        bool matchesLead = Matches(g.Rank, lead) || (trailingOne && Matches(g.Rank - 1, lead));
        if (!flat && !matchesLead)
            throw new ArgumentException(
                $"{name} must hold one value per row: [{rows}] or [{string.Join(", ", lead)}] (optionally with a trailing 1); got [{string.Join(", ", g.Shape.ToArray())}].", name);
    }
}
