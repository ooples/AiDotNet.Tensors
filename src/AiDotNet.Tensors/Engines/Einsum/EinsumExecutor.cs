using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Einsum;

/// <summary>
/// Executes a planned einsum by walking the <see cref="EinsumPath"/> and
/// applying each pairwise contraction.
/// </summary>
/// <remarks>
/// <para>
/// The v1 implementation uses a correctness-first generic pairwise
/// contraction kernel (O(∏ merged-label sizes) per step). It handles
/// diagonals (repeated labels within one operand), partial reductions
/// (labels dropped before contraction), ellipsis broadcasting, and multi-way
/// contractions ordered by the greedy path optimiser.
/// </para>
/// <para>
/// A subsequent commit will add a BatchMatMul fast-path that routes
/// non-diagonal two-operand contractions through <c>TensorMatMul</c> /
/// <c>BatchMatMul</c> for speed.
/// </para>
/// </remarks>
public static class EinsumExecutor
{
    /// <summary>
    /// Evaluates the equation + path against the given operand tensors and
    /// returns the resulting tensor. Operand shapes must match
    /// <see cref="EinsumShapeBinding.OperandShapes"/>.
    /// </summary>
    public static Tensor<T> Execute<T>(
        EinsumShapeBinding binding,
        EinsumPath path,
        Tensor<T>[] operands)
    {
        if (binding is null) throw new ArgumentNullException(nameof(binding));
        if (path is null) throw new ArgumentNullException(nameof(path));
        if (operands is null) throw new ArgumentNullException(nameof(operands));
        if (operands.Length != binding.Equation.Operands.Count)
            throw new ArgumentException(
                $"Expected {binding.Equation.Operands.Count} tensor(s), got {operands.Length}");
        for (int i = 0; i < operands.Length; i++)
        {
            var operand = operands[i] ?? throw new ArgumentNullException(nameof(operands), $"Operand {i} is null.");
            int[] bound = binding.OperandShapes[i];
            int[] actual = operand._shape;
            bool matches = bound.Length == actual.Length;
            for (int d = 0; matches && d < actual.Length; d++) matches = bound[d] == actual[d];
            if (!matches)
                throw new ArgumentException(
                    $"Operand {i} has shape [{string.Join(", ", actual)}] but the binding was computed for " +
                    $"[{string.Join(", ", bound)}].", nameof(operands));
        }

        // Half/BFloat16: contract in float32 and round each output once. The generic kernels below accumulate in T,
        // where a Half running sum stops growing at 2048 (PyTorch's einsum contracts half operands in float32 too).
        if (CpuEngine.IsLowPrecisionFloat<T>())
        {
            var widened = new Tensor<float>[operands.Length];
            for (int i = 0; i < operands.Length; i++)
            {
                var operand = operands[i];
                widened[i] = new Tensor<float>(CpuEngine.WidenToFloat(ReadOnlyKernelArray.Of(operand.ReadFlattened()), operand.Length),
                    (int[])operand._shape.Clone());
            }
            var contracted = Execute(binding, path, widened);
            return new Tensor<T>(CpuEngine.NarrowFromFloat<T>(contracted.ToArray()), (int[])contracted._shape.Clone());
        }

        var eq = binding.Equation;
        int batchRank = binding.BatchDims.Length;

        // 1. Expand each operand's ellipsis dims (if any) into synthetic
        //    digit-labeled batch dims, right-aligned with the global batch
        //    shape. Operands without ellipsis get leading size-1 dims when
        //    any other operand has ellipsis.
        var liveTensors = new List<Tensor<T>>(operands.Length);
        var liveLabels = new List<char[]>(operands.Length);
        for (int i = 0; i < operands.Length; i++)
        {
            var (t, lbls) = ExpandOperand(operands[i], eq.Operands[i], binding, batchRank);
            liveTensors.Add(t);
            liveLabels.Add(lbls);
        }

        // Output labels (with ellipsis expanded to synth digit labels).
        var outputLabels = ExpandEllipsis(eq.Output, batchRank).ToArray();

        // 2. Single-operand case: normalise to the output directly.
        if (liveTensors.Count == 1)
        {
            var single = NormalizeSingle(liveTensors[0], liveLabels[0], outputLabels, binding.LabelSizes, binding.BatchDims);
            // NormalizeSingle returns its source unchanged for an identity mapping. That source is either the caller's
            // operand or (for an ellipsis operand) a storage-sharing view ExpandOperand made of it, so compare with the
            // expanded tensor: either way the result would alias the input and a write to it would change the input.
            return ReferenceEquals(single, liveTensors[0]) ? single.Clone() : single;
        }

        // 3. Multi-operand: walk path steps.
        for (int s = 0; s < path.Steps.Count; s++)
        {
            var step = path.Steps[s];
            var A = liveTensors[step.LeftIndex];
            var la = liveLabels[step.LeftIndex];
            var B = liveTensors[step.RightIndex];
            var lb = liveLabels[step.RightIndex];

            // Expand step.ResultLabels '@' marker to explicit digit labels.
            char[] stepResultLabels = ExpandMarker(step.ResultLabels, batchRank);

            // Reduce labels from A that appear only in A and not in lb/result,
            // and same for B. This keeps the pairwise kernel's iteration
            // volume minimal.
            char[] aKeep = FilterKeep(la, lb, stepResultLabels);
            char[] bKeep = FilterKeep(lb, la, stepResultLabels);

            var aNorm = NormalizeSingle(A, la, aKeep, binding.LabelSizes, binding.BatchDims);
            var bNorm = NormalizeSingle(B, lb, bKeep, binding.LabelSizes, binding.BatchDims);

            var C = PairwiseContract(aNorm, aKeep, bNorm, bKeep, stepResultLabels, binding.LabelSizes, binding.BatchDims);

            // Replace in live lists: remove two, append one.
            int hi = Math.Max(step.LeftIndex, step.RightIndex);
            int lo = Math.Min(step.LeftIndex, step.RightIndex);
            liveTensors.RemoveAt(hi);
            liveTensors.RemoveAt(lo);
            liveLabels.RemoveAt(hi);
            liveLabels.RemoveAt(lo);

            liveTensors.Add(C);
            liveLabels.Add(stepResultLabels);
        }

        // 4. The last live tensor carries the result. Its labels may need to
        //    be permuted to match the final outputLabels order.
        var finalTensor = liveTensors[0];
        var finalLabels = liveLabels[0];
        if (!finalLabels.SequenceEqual(outputLabels))
        {
            finalTensor = NormalizeSingle(finalTensor, finalLabels, outputLabels, binding.LabelSizes, binding.BatchDims);
        }
        return finalTensor;
    }

    // -- Ellipsis expansion --------------------------------------------------

    private static (Tensor<T>, char[]) ExpandOperand<T>(
        Tensor<T> operand,
        OperandLabels opLabels,
        EinsumShapeBinding binding,
        int batchRank)
    {
        // If the equation has no ellipsis at all, operand is unchanged and
        // labels are as-is.
        if (!binding.Equation.HasEllipsis)
        {
            return (operand, opLabels.Labels.ToArray());
        }

        int localEllipsisCount = opLabels.HasEllipsis
            ? operand.Rank - opLabels.MinimumRank
            : 0;
        int padLeadingOnes = batchRank - localEllipsisCount;

        // Assemble new shape: before-ellipsis dims + size-1 pads + local
        // ellipsis dims + after-ellipsis dims.
        var newShape = new List<int>(operand.Rank + padLeadingOnes);
        var newLabels = new List<char>(opLabels.Labels.Count + batchRank);

        int cursor = 0;
        // Before-ellipsis explicit dims.
        for (int i = 0; i < opLabels.CountBeforeEllipsis; i++)
        {
            newShape.Add(operand.Shape[cursor]);
            newLabels.Add(opLabels.Labels[i]);
            cursor++;
        }

        // Ellipsis region: padLeadingOnes size-1 dims, then the operand's
        // local ellipsis dims.
        for (int i = 0; i < padLeadingOnes; i++)
        {
            newShape.Add(1);
            newLabels.Add((char)('0' + i));
        }
        for (int i = 0; i < localEllipsisCount; i++)
        {
            newShape.Add(operand.Shape[cursor]);
            newLabels.Add((char)('0' + padLeadingOnes + i));
            cursor++;
        }

        // After-ellipsis explicit dims.
        int afterStart = opLabels.Labels.Count - opLabels.CountAfterEllipsis;
        for (int i = 0; i < opLabels.CountAfterEllipsis; i++)
        {
            newShape.Add(operand.Shape[cursor]);
            newLabels.Add(opLabels.Labels[afterStart + i]);
            cursor++;
        }

        // If operand has no ellipsis but equation does, the above adds the
        // size-1 synth batch labels at position 0 (since CountBeforeEllipsis = 0
        // and padLeadingOnes = batchRank). That's the intended behaviour.

        // Reshape is O(1) for contiguous tensors (a stride-view rewrite), so
        // we don't bother short-circuiting the equal-shape case.
        var shapeArr = newShape.ToArray();
        var reshaped = operand.Reshape(shapeArr);
        return (reshaped, newLabels.ToArray());
    }

    private static IEnumerable<char> ExpandEllipsis(OperandLabels labels, int batchRank)
    {
        if (!labels.HasEllipsis)
        {
            foreach (var c in labels.Labels) yield return c;
            yield break;
        }
        for (int i = 0; i < labels.EllipsisPosition; i++) yield return labels.Labels[i];
        for (int i = 0; i < batchRank; i++) yield return (char)('0' + i);
        for (int i = labels.EllipsisPosition; i < labels.Labels.Count; i++) yield return labels.Labels[i];
    }

    private static char[] ExpandMarker(IReadOnlyList<char> labels, int batchRank)
    {
        // The path optimiser uses '@' as a single marker for the batch block.
        // Expand it to the synth digit labels.
        var result = new List<char>(labels.Count + batchRank);
        foreach (var c in labels)
        {
            if (c == EinsumPathOptimizer.EllipsisMarker)
            {
                for (int i = 0; i < batchRank; i++) result.Add((char)('0' + i));
            }
            else
            {
                result.Add(c);
            }
        }
        return result.ToArray();
    }

    private static char[] FilterKeep(char[] selfLabels, char[] otherLabels, char[] outLabels)
    {
        // Keep any label of self that also appears in (other ∪ out).
        var keepSet = new HashSet<char>(otherLabels);
        foreach (var c in outLabels) keepSet.Add(c);
        var seen = new HashSet<char>();
        var ordered = new List<char>(selfLabels.Length);
        foreach (var c in selfLabels)
        {
            if (keepSet.Contains(c) && seen.Add(c)) ordered.Add(c);
        }
        return ordered.ToArray();
    }

    // -- Single-operand normalisation ---------------------------------------

    /// <summary>
    /// Produces a new tensor whose label sequence is exactly <paramref name="targetLabels"/>.
    /// Handles diagonals (repeated labels collapse), reductions (labels not
    /// in target are summed out), and arbitrary permutations.
    /// </summary>
    private static Tensor<T> NormalizeSingle<T>(
        Tensor<T> source,
        char[] sourceLabels,
        char[] targetLabels,
        IReadOnlyDictionary<char, int> labelSizes,
        int[] batchDims)
    {
        // Fast identity short-circuit: when labels already match in order with no duplicates and no broadcast needed,
        // return source directly without allocating or copying.
        // Identity shortcut is dense-only: a sparse source cannot be cloned or made contiguous downstream, so it must
        // be materialized through the generic indexer loop below.
        if (sourceLabels.Length == targetLabels.Length && !source.IsSparse)
        {
            bool identical = true;
            for (int i = 0; i < sourceLabels.Length; i++)
            {
                if (sourceLabels[i] != targetLabels[i]) { identical = false; break; }
            }
            if (identical)
            {
                bool hasDup = false;
                for (int i = 0; i < sourceLabels.Length && !hasDup; i++)
                    for (int j = i + 1; j < sourceLabels.Length; j++)
                        if (sourceLabels[i] == sourceLabels[j]) { hasDup = true; break; }
                if (!hasDup)
                {
                    bool sameShape = true;
                    for (int i = 0; i < targetLabels.Length; i++)
                    {
                        char c = targetLabels[i];
                        int expected = c >= '0' && c <= '9' ? batchDims[c - '0'] : labelSizes[c];
                        if (source._shape[i] != expected) { sameShape = false; break; }
                    }
                    if (sameShape) return source;
                }
            }
        }

        var numOps = MathHelper.GetNumericOperations<T>();

        // Size per label (for batch synth labels, look up batchDims).
        int SizeOf(char c) => c >= '0' && c <= '9'
            ? batchDims[c - '0']
            : labelSizes[c];

        // Target shape.
        var targetShape = new int[targetLabels.Length];
        for (int i = 0; i < targetLabels.Length; i++)
            targetShape[i] = SizeOf(targetLabels[i]);

        var result = new Tensor<T>(targetShape);

        // Distinct source labels, in sourceLabels order.
        var distinctSourceLabels = new List<char>(sourceLabels.Length);
        for (int i = 0; i < sourceLabels.Length; i++)
            if (!distinctSourceLabels.Contains(sourceLabels[i])) distinctSourceLabels.Add(sourceLabels[i]);

        var distinctSizes = new int[distinctSourceLabels.Count];
        for (int i = 0; i < distinctSizes.Length; i++)
        {
            distinctSizes[i] = SizeOf(distinctSourceLabels[i]);
            if (distinctSizes[i] == 0) return result;
        }

        var sourceShape = source.Shape;

        // Precompute label index maps once instead of calling IndexOf inside the inner loop.
        var srcLabelMap = new int[sourceLabels.Length];
        for (int i = 0; i < sourceLabels.Length; i++)
            srcLabelMap[i] = distinctSourceLabels.IndexOf(sourceLabels[i]);

        var tgtLabelMap = new int[targetLabels.Length];
        bool missingTarget = false;
        for (int i = 0; i < targetLabels.Length; i++)
        {
            int pos = distinctSourceLabels.IndexOf(targetLabels[i]);
            if (pos < 0) { missingTarget = true; break; }
            tgtLabelMap[i] = pos;
        }
        if (missingTarget) return result;

        // Fast span path for dense float/double (no per-element indexer or numOps dispatch). A sparse source has no
        // dense storage to lease (Contiguous() throws on it), so it stays on the generic indexer loop below.
        if ((typeof(T) == typeof(float) || typeof(T) == typeof(double)) && !source.IsSparse)
        {
            var srcContig = source.IsContiguous ? source : source.Contiguous();
            using var sLease = srcContig.Lease();
            using var rLease = result.LeaseWritable();
            var srcStrides = new int[sourceLabels.Length];
            for (int i = 0; i < sourceLabels.Length; i++)
            {
                if (sourceShape[i] != 1 && sourceShape[i] != distinctSizes[srcLabelMap[i]])
                    throw new ArgumentException(
                        $"Einsum operand axis {i} has extent {sourceShape[i]} but label '{sourceLabels[i]}' is bound to {distinctSizes[srcLabelMap[i]]}.");
                srcStrides[i] = sourceShape[i] == 1 ? 0 : srcContig._strides[i];
            }
            int sLen = sLease.Span.Length;
            int rLen = rLease.Span.Length;
            var tgtStrides = result._strides;
            var iterFast = new int[distinctSizes.Length];

            if (typeof(T) == typeof(float))
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sLease.Span));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rLease.Span));
                while (true)
                {
                    int sFlat = 0;
                    for (int i = 0; i < srcLabelMap.Length; i++) sFlat += iterFast[srcLabelMap[i]] * srcStrides[i];
                    int tFlat = 0;
                    for (int i = 0; i < tgtLabelMap.Length; i++) tFlat += iterFast[tgtLabelMap[i]] * tgtStrides[i];
                    if ((uint)sFlat >= (uint)sLen || (uint)tFlat >= (uint)rLen)
                        throw new IndexOutOfRangeException("Einsum index outside the operand or result storage.");
                    Unsafe.Add(ref rRef, tFlat) += Unsafe.Add(ref sRef, sFlat);
                    if (!AdvanceIndex(iterFast, distinctSizes)) break;
                }
            }
            else
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sLease.Span));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rLease.Span));
                while (true)
                {
                    int sFlat = 0;
                    for (int i = 0; i < srcLabelMap.Length; i++) sFlat += iterFast[srcLabelMap[i]] * srcStrides[i];
                    int tFlat = 0;
                    for (int i = 0; i < tgtLabelMap.Length; i++) tFlat += iterFast[tgtLabelMap[i]] * tgtStrides[i];
                    if ((uint)sFlat >= (uint)sLen || (uint)tFlat >= (uint)rLen)
                        throw new IndexOutOfRangeException("Einsum index outside the operand or result storage.");
                    Unsafe.Add(ref rRef, tFlat) += Unsafe.Add(ref sRef, sFlat);
                    if (!AdvanceIndex(iterFast, distinctSizes)) break;
                }
            }
            return result;
        }

        FillZero(result, numOps);

        // Generic fallback for non-float/double types.
        var iter = new int[distinctSizes.Length];
        var srcIdx = new int[sourceLabels.Length];
        var tgtIdx = new int[targetLabels.Length];
        while (true)
        {
            for (int i = 0; i < sourceLabels.Length; i++)
            {
                int idx = iter[srcLabelMap[i]];
                if (sourceShape[i] == 1) idx = 0;
                srcIdx[i] = idx;
            }
            for (int i = 0; i < targetLabels.Length; i++)
                tgtIdx[i] = iter[tgtLabelMap[i]];

            var v = source[srcIdx];
            var cur = result[tgtIdx];
            result[tgtIdx] = numOps.Add(cur, v);

            if (!AdvanceIndex(iter, distinctSizes)) break;
        }

        return result;
    }

    // -- Pairwise contraction ----------------------------------------------

    private static Tensor<T> PairwiseContract<T>(
        Tensor<T> A, char[] la,
        Tensor<T> B, char[] lb,
        char[] targetLabels,
        IReadOnlyDictionary<char, int> labelSizes,
        int[] batchDims)
    {
        var numOps = MathHelper.GetNumericOperations<T>();

        int SizeOf(char c) => c >= '0' && c <= '9'
            ? batchDims[c - '0']
            : labelSizes[c];

        // Union of all labels involved in this pairwise contraction.
        var allLabels = new List<char>(la.Length + lb.Length + targetLabels.Length);
        for (int i = 0; i < la.Length; i++) if (!allLabels.Contains(la[i])) allLabels.Add(la[i]);
        for (int i = 0; i < lb.Length; i++) if (!allLabels.Contains(lb[i])) allLabels.Add(lb[i]);
        for (int i = 0; i < targetLabels.Length; i++) if (!allLabels.Contains(targetLabels[i])) allLabels.Add(targetLabels[i]);

        var allSizes = new int[allLabels.Count];
        bool hasZero = false;
        for (int i = 0; i < allSizes.Length; i++)
        {
            allSizes[i] = SizeOf(allLabels[i]);
            if (allSizes[i] == 0) hasZero = true;
        }

        var targetShape = new int[targetLabels.Length];
        for (int i = 0; i < targetLabels.Length; i++)
            targetShape[i] = SizeOf(targetLabels[i]);
        var result = new Tensor<T>(targetShape);
        if (hasZero)
        {
            if (typeof(T) != typeof(float) && typeof(T) != typeof(double)) FillZero(result, numOps);
            return result;
        }

        var aContig = A.IsContiguous ? A : A.Contiguous();
        var bContig = B.IsContiguous ? B : B.Contiguous();
        var aShape = aContig.Shape;
        var bShape = bContig.Shape;

        using var aLease = aContig.Lease();
        using var bLease = bContig.Lease();
        using var rLease = result.LeaseWritable();
        var aSpan = aLease.Span;
        var bSpan = bLease.Span;
        var rSpan = rLease.Span;

        var aMap = new int[la.Length];
        var aStrides = new int[la.Length];
        for (int i = 0; i < la.Length; i++)
        {
            aMap[i] = allLabels.IndexOf(la[i]);
            aStrides[i] = aShape[i] == 1 ? 0 : aContig._strides[i];
        }

        var bMap = new int[lb.Length];
        var bStrides = new int[lb.Length];
        for (int i = 0; i < lb.Length; i++)
        {
            bMap[i] = allLabels.IndexOf(lb[i]);
            bStrides[i] = bShape[i] == 1 ? 0 : bContig._strides[i];
        }

        var tMap = new int[targetLabels.Length];
        var tStrides = result._strides;
        for (int i = 0; i < targetLabels.Length; i++)
            tMap[i] = allLabels.IndexOf(targetLabels[i]);

        var iter = new int[allLabels.Count];

        if (typeof(T) == typeof(float))
        {
            ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(aSpan));
            ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(bSpan));
            ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rSpan));
            float aSc = la.Length == 0 ? aRef : 1f;
            float bSc = lb.Length == 0 ? bRef : 1f;
            while (true)
            {
                int aFlat = 0;
                for (int i = 0; i < aMap.Length; i++) aFlat += iter[aMap[i]] * aStrides[i];
                int bFlat = 0;
                for (int i = 0; i < bMap.Length; i++) bFlat += iter[bMap[i]] * bStrides[i];
                int tFlat = 0;
                for (int i = 0; i < tMap.Length; i++) tFlat += iter[tMap[i]] * tStrides[i];
                float av = aMap.Length == 0 ? aSc : Unsafe.Add(ref aRef, aFlat);
                float bv = bMap.Length == 0 ? bSc : Unsafe.Add(ref bRef, bFlat);
                Unsafe.Add(ref rRef, tFlat) += av * bv;
                if (!AdvanceIndex(iter, allSizes)) break;
            }
            return result;
        }

        if (typeof(T) == typeof(double))
        {
            ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(aSpan));
            ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(bSpan));
            ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rSpan));
            double aSc = la.Length == 0 ? aRef : 1.0;
            double bSc = lb.Length == 0 ? bRef : 1.0;
            while (true)
            {
                int aFlat = 0;
                for (int i = 0; i < aMap.Length; i++) aFlat += iter[aMap[i]] * aStrides[i];
                int bFlat = 0;
                for (int i = 0; i < bMap.Length; i++) bFlat += iter[bMap[i]] * bStrides[i];
                int tFlat = 0;
                for (int i = 0; i < tMap.Length; i++) tFlat += iter[tMap[i]] * tStrides[i];
                double av = aMap.Length == 0 ? aSc : Unsafe.Add(ref aRef, aFlat);
                double bv = bMap.Length == 0 ? bSc : Unsafe.Add(ref bRef, bFlat);
                Unsafe.Add(ref rRef, tFlat) += av * bv;
                if (!AdvanceIndex(iter, allSizes)) break;
            }
            return result;
        }

        FillZero(result, numOps);
        var aScalar = la.Length == 0 ? aSpan[0] : numOps.One;
        var bScalar = lb.Length == 0 ? bSpan[0] : numOps.One;

        while (true)
        {
            int aFlat = 0;
            for (int i = 0; i < aMap.Length; i++)
                aFlat += iter[aMap[i]] * aStrides[i];

            int bFlat = 0;
            for (int i = 0; i < bMap.Length; i++)
                bFlat += iter[bMap[i]] * bStrides[i];

            int tFlat = 0;
            for (int i = 0; i < tMap.Length; i++)
                tFlat += iter[tMap[i]] * tStrides[i];

            var a = aMap.Length == 0 ? aScalar : aSpan[aFlat];
            var b = bMap.Length == 0 ? bScalar : bSpan[bFlat];
            var prod = numOps.Multiply(a, b);
            rSpan[tFlat] = numOps.Add(rSpan[tFlat], prod);

            if (!AdvanceIndex(iter, allSizes)) break;
        }

        return result;
    }

    // -- Helpers -----------------------------------------------------------

    private static Dictionary<char, List<int>> BuildPositions(char[] labels)
    {
        var d = new Dictionary<char, List<int>>();
        for (int i = 0; i < labels.Length; i++)
        {
            if (!d.TryGetValue(labels[i], out var list))
            {
                list = new List<int>();
                d[labels[i]] = list;
            }
            list.Add(i);
        }
        return d;
    }

    private static bool AdvanceIndex(int[] iter, int[] sizes)
    {
        // Lexicographic increment over `sizes`; return false if we wrapped
        // past the end of the iteration.
        if (iter.Length == 0) return false;
        int k = iter.Length - 1;
        while (k >= 0)
        {
            iter[k]++;
            if (iter[k] < sizes[k]) return true;
            iter[k] = 0;
            k--;
        }
        return false;
    }

    private static void FillZero<T>(Tensor<T> t, INumericOperations<T> numOps)
    {
        var zero = numOps.Zero;
        using var spanLease = t.LeaseWritable();
        var span = spanLease.Span;
        for (int i = 0; i < span.Length; i++) span[i] = zero;
    }
}
