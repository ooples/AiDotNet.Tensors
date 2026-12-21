// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.DevicePrimitives.Cpu;

/// <summary>
/// CPU reference implementation of <see cref="IDevicePrimitives"/>. Uses
/// the existing <see cref="MathHelper"/> numeric ops + a small set of
/// straightforward sequential algorithms. The GPU backends (Thrust/CUB,
/// rocThrust) are expected to massively outperform this on large
/// inputs; the CPU path is here so backend-agnostic code (the data
/// loader, the distributed reducer, custom user kernels) doesn't need
/// to special-case "no GPU available".
/// </summary>
public sealed class CpuDevicePrimitives : IDevicePrimitives
{
    /// <inheritdoc/>
    public Tensor<T> Reduce<T>(Tensor<T> input, int axis = -1, ReductionKind kind = ReductionKind.Sum)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        if (axis == -1)
        {
            // Reduce all elements to a scalar tensor.
            using var srcLease = input.Lease();
            var src = srcLease.Span;
            // Empty input has no elements to seed the accumulator. NumPy/
            // PyTorch return the reduction's identity element here (0 for
            // Sum, 1 for Prod, +Inf/-Inf for Min/Max), but we don't have
            // a reliable cross-numeric-type identity for Min/Max without
            // pulling in INumericOperations.MaxValue/MinValue — so the
            // safest contract is to fail loudly with a diagnostic rather
            // than silently produce an unsound zero. Sum and Prod still
            // get a defined identity (Zero / One via the ops surface).
            if (src.Length == 0)
            {
                if (kind == ReductionKind.Sum)
                {
                    var s = new Tensor<T>(new[] { 1 });
                    s.AsWritableSpan()[0] = ops.Zero;
                    return s;
                }
                if (kind == ReductionKind.Product)
                {
                    var s = new Tensor<T>(new[] { 1 });
                    s.AsWritableSpan()[0] = ops.One;
                    return s;
                }
                throw new ArgumentException(
                    $"Cannot reduce an empty tensor with kind={kind} — Min/Max have no defined identity.",
                    nameof(input));
            }
            T acc;
            if (typeof(T) == typeof(float))
            {
                float r = ReduceAllFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src)), src.Length, kind);
                acc = Unsafe.As<float, T>(ref r);
            }
            else if (typeof(T) == typeof(double))
            {
                double r = ReduceAllDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src)), src.Length, kind);
                acc = Unsafe.As<double, T>(ref r);
            }
            else
            {
                acc = src[0];
                for (int i = 1; i < src.Length; i++) acc = Combine(acc, src[i], ops, kind);
            }
            var scalar = new Tensor<T>(new[] { 1 });
            using var scalarKeep1 = new KeepAliveScope(scalar);
            scalar.AsWritableSpanUnmarked()[0] = acc;
            return scalar;
        }
        // Reduce along a single axis.
        if (axis < 0 || axis >= input.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));
        int outer = 1, axisLen = input._shape[axis], inner = 1;
        for (int d = 0; d < axis; d++) outer *= input._shape[d];
        for (int d = axis + 1; d < input.Rank; d++) inner *= input._shape[d];

        var outShape = new int[input.Rank - 1];
        for (int d = 0, j = 0; d < input.Rank; d++) if (d != axis) outShape[j++] = input._shape[d];
        var output = new Tensor<T>(outShape);
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;

        // An empty reduction axis: Sum and Product yield their identities, Min and Max are rejected (as for a whole
        // empty tensor). The output storage is not guaranteed to be zeroed, so it is always written here.
        if (axisLen == 0)
        {
            if (kind != ReductionKind.Sum && kind != ReductionKind.Product)
                throw new ArgumentException(
                    $"Cannot reduce an empty axis with kind={kind} — Min/Max have no defined identity.", nameof(input));
            outSpan.Fill(kind == ReductionKind.Sum ? ops.Zero : ops.One);
            return output;
        }

        if (typeof(T) == typeof(float))
        {
            if (outer > 0 && inner > 0 && axisLen > 0)
                ReduceAxisFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan)),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan)), outer, axisLen, inner, kind);
        }
        else if (typeof(T) == typeof(double))
        {
            if (outer > 0 && inner > 0 && axisLen > 0)
                ReduceAxisDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan)),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan)), outer, axisLen, inner, kind);
        }
        else
        {
            for (int o = 0; o < outer; o++)
            {
                for (int i = 0; i < inner; i++)
                {
                    T acc = inSpan[(o * axisLen) * inner + i];
                    for (int a = 1; a < axisLen; a++)
                        acc = Combine(acc, inSpan[(o * axisLen + a) * inner + i], ops, kind);
                    outSpan[o * inner + i] = acc;
                }
            }
        }
        return output;
    }

    /// <inheritdoc/>
    public Tensor<T> Scan<T>(Tensor<T> input, int axis = -1, ReductionKind kind = ReductionKind.Sum, bool exclusive = false)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        int actualAxis = axis < 0 ? input.Rank - 1 : axis;
        if (actualAxis < 0 || actualAxis >= input.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));

        int outer = 1, axisLen = input._shape[actualAxis], inner = 1;
        for (int d = 0; d < actualAxis; d++) outer *= input._shape[d];
        for (int d = actualAxis + 1; d < input.Rank; d++) inner *= input._shape[d];

        var output = new Tensor<T>((int[])input._shape.Clone());
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var outSpanLease = output.LeaseWritable();
        var outSpan = outSpanLease.Span;
        T identity = kind switch
        {
            ReductionKind.Sum => ops.Zero,
            ReductionKind.Product => ops.One,
            ReductionKind.Min => ops.MaxValue,
            ReductionKind.Max => ops.MinValue,
            _ => ops.Zero,
        };

        if (typeof(T) == typeof(float))
        {
            if (outer > 0 && inner > 0 && axisLen > 0)
                ScanFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan)),
                    ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outSpan)), outer, axisLen, inner, kind, exclusive);
            return output;
        }
        if (typeof(T) == typeof(double))
        {
            if (outer > 0 && inner > 0 && axisLen > 0)
                ScanDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan)),
                    ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outSpan)), outer, axisLen, inner, kind, exclusive);
            return output;
        }

        for (int o = 0; o < outer; o++)
        {
            for (int i = 0; i < inner; i++)
            {
                T acc = identity;
                for (int a = 0; a < axisLen; a++)
                {
                    int idx = (o * axisLen + a) * inner + i;
                    if (exclusive)
                    {
                        outSpan[idx] = acc;
                        acc = Combine(acc, inSpan[idx], ops, kind);
                    }
                    else
                    {
                        acc = Combine(acc, inSpan[idx], ops, kind);
                        outSpan[idx] = acc;
                    }
                }
            }
        }
        return output;
    }

    /// <inheritdoc/>
    public Tensor<T> Sort<T>(Tensor<T> input, int axis = -1, bool descending = false)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        // Resolve and validate the axis BEFORE any shape indexing — without
        // this, a bad axis hit `_shape[axis]` deep inside SortAxis and
        // surfaced as IndexOutOfRangeException with no parameter context.
        int actualAxis = axis < 0 ? input.Rank - 1 : axis;
        if (actualAxis < 0 || actualAxis >= input.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));
        var output = new Tensor<T>((int[])input._shape.Clone());
        using var inputKeep1 = new KeepAliveScope(input);
        using var outputKeep1 = new KeepAliveScope(output);
        input.AsSpanUnmarked().CopyTo(output.AsWritableSpanUnmarked());
        SortAxis<T>(output, actualAxis, descending, ops);
        return output;
    }

    /// <inheritdoc/>
    public Tensor<int> ArgSort<T>(Tensor<T> input, int axis = -1, bool descending = false)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        int actualAxis = axis < 0 ? input.Rank - 1 : axis;
        if (actualAxis < 0 || actualAxis >= input.Rank)
            throw new ArgumentOutOfRangeException(nameof(axis));
        int outer = 1, axisLen = input._shape[actualAxis], inner = 1;
        for (int d = 0; d < actualAxis; d++) outer *= input._shape[d];
        for (int d = actualAxis + 1; d < input.Rank; d++) inner *= input._shape[d];

        var indices = new Tensor<int>((int[])input._shape.Clone());
        using var inSpanLease = input.Lease();
        var inSpan = inSpanLease.Span;
        using var idxSpanLease = indices.LeaseWritable();
        var idxSpan = idxSpanLease.Span;
        if (typeof(T) == typeof(float))
        {
            if (outer > 0 && inner > 0 && axisLen > 0)
                ArgSortFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(inSpan)), idxSpan, outer, axisLen, inner, descending);
            return indices;
        }
        if (typeof(T) == typeof(double))
        {
            if (outer > 0 && inner > 0 && axisLen > 0)
                ArgSortDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(inSpan)), idxSpan, outer, axisLen, inner, descending);
            return indices;
        }

        var keys = new T[axisLen];
        var idx = new int[axisLen];

        for (int o = 0; o < outer; o++)
        {
            for (int i = 0; i < inner; i++)
            {
                for (int a = 0; a < axisLen; a++)
                {
                    keys[a] = inSpan[(o * axisLen + a) * inner + i];
                    idx[a] = a;
                }
                Array.Sort(keys, idx, Comparer<T>.Create((x, y) =>
                {
                    int c = ops.LessThan(x, y) ? -1 : ops.GreaterThan(x, y) ? 1 : 0;
                    return descending ? -c : c;
                }));
                for (int a = 0; a < axisLen; a++)
                    idxSpan[(o * axisLen + a) * inner + i] = idx[a];
            }
        }
        return indices;
    }

    /// <inheritdoc/>
    public Tensor<int> Histogram<T>(Tensor<T> input, int bins, T lo, T hi)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (bins < 1) throw new ArgumentOutOfRangeException(nameof(bins));
        var ops = MathHelper.GetNumericOperations<T>();
        // Reject hi <= lo before any width math. Generic
        // ops.Divide on integer T with `(hi - lo) / bins` could collapse
        // to 0 even when hi > lo (e.g. T=int, lo=0, hi=3, bins=4 →
        // width=0). Computing widthD in double space side-steps both
        // the integer-division collapse and any NaN-from-zero-width
        // fallout downstream.
        double loD = ops.ToDouble(lo);
        double hiD = ops.ToDouble(hi);
        if (!(hiD > loD))
            throw new ArgumentException("Histogram requires hi > lo.", nameof(hi));
        double widthD = (hiD - loD) / bins;

        var output = new Tensor<int>(new[] { bins });
        using var countsLease = output.LeaseWritable();
        var counts = countsLease.Span;
        counts.Clear(); // counts are incremented below; tensor storage is not guaranteed to start zeroed
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        if (typeof(T) == typeof(float))
        {
            if (src.Length > 0)
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
                float loF = (float)loD, hiF = (float)hiD;
                for (int i = 0; i < src.Length; i++)
                {
                    float v = Unsafe.Add(ref sRef, i);
                    if (v < loF || !(v < hiF)) continue;
                    int bin = (int)((v - loD) / widthD); // divide: 1/width overflows for subnormal widths
                    if (bin == bins) bin = bins - 1;
                    counts[bin]++;
                }
            }
        }
        else if (typeof(T) == typeof(double))
        {
            if (src.Length > 0)
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(src));
                for (int i = 0; i < src.Length; i++)
                {
                    double v = Unsafe.Add(ref sRef, i);
                    if (v < loD || !(v < hiD)) continue;
                    int bin = (int)((v - loD) / widthD); // divide: 1/width overflows for subnormal widths
                    if (bin == bins) bin = bins - 1;
                    counts[bin]++;
                }
            }
        }
        else
        {
            for (int i = 0; i < src.Length; i++)
            {
                T v = src[i];
                if (ops.LessThan(v, lo) || !ops.LessThan(v, hi)) continue;
                double offD = ops.ToDouble(v) - loD;
                int bin = (int)(offD / widthD);
                if (bin == bins) bin = bins - 1;
                counts[bin]++;
            }
        }
        return output;
    }

    /// <inheritdoc/>
    public (Tensor<T> Values, Tensor<int> Counts) RunLengthEncode<T>(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var ops = MathHelper.GetNumericOperations<T>();
        using var srcLease = input.Lease();
        var src = srcLease.Span;
        if (src.Length == 0)
            return (new Tensor<T>(new[] { 0 }), new Tensor<int>(new[] { 0 }));

        var values = new List<T>();
        var counts = new List<int>();
        T cur = src[0]; int run = 1;
        for (int i = 1; i < src.Length; i++)
        {
            if (ops.Equals(src[i], cur)) run++;
            else { values.Add(cur); counts.Add(run); cur = src[i]; run = 1; }
        }
        values.Add(cur); counts.Add(run);

        var vTensor = new Tensor<T>(new[] { values.Count });
        var cTensor = new Tensor<int>(new[] { counts.Count });
        using var vSpanLease = vTensor.LeaseWritable();
        var vSpan = vSpanLease.Span;
        using var cSpanLease = cTensor.LeaseWritable();
        var cSpan = cSpanLease.Span;
        for (int i = 0; i < values.Count; i++) { vSpan[i] = values[i]; cSpan[i] = counts[i]; }
        return (vTensor, cTensor);
    }

    private static T Combine<T>(T a, T b, Interfaces.INumericOperations<T> ops, ReductionKind kind) => kind switch
    {
        ReductionKind.Sum => ops.Add(a, b),
        ReductionKind.Product => ops.Multiply(a, b),
        ReductionKind.Min => ops.LessThan(b, a) ? b : a,
        ReductionKind.Max => ops.GreaterThan(b, a) ? b : a,
        _ => throw new ArgumentException($"Unknown reduction kind {kind}.", nameof(kind)),
    };

    private static void SortAxis<T>(Tensor<T> t, int axis, bool descending, Interfaces.INumericOperations<T> ops)
    {
        int outer = 1, axisLen = t._shape[axis], inner = 1;
        for (int d = 0; d < axis; d++) outer *= t._shape[d];
        for (int d = axis + 1; d < t.Rank; d++) inner *= t._shape[d];

        using var spanLease = t.LeaseWritable();
        var span = spanLease.Span;
        if (typeof(T) == typeof(float))
        {
            if (outer > 0 && inner > 0 && axisLen > 0)
                SortAxisFloat(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span)), outer, axisLen, inner, descending);
            return;
        }
        if (typeof(T) == typeof(double))
        {
            if (outer > 0 && inner > 0 && axisLen > 0)
                SortAxisDouble(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span)), outer, axisLen, inner, descending);
            return;
        }
        var buf = new T[axisLen];
        for (int o = 0; o < outer; o++)
        {
            for (int i = 0; i < inner; i++)
            {
                for (int a = 0; a < axisLen; a++) buf[a] = span[(o * axisLen + a) * inner + i];
                Array.Sort(buf, Comparer<T>.Create((x, y) =>
                {
                    int c = ops.LessThan(x, y) ? -1 : ops.GreaterThan(x, y) ? 1 : 0;
                    return descending ? -c : c;
                }));
                for (int a = 0; a < axisLen; a++) span[(o * axisLen + a) * inner + i] = buf[a];
            }
        }
    }

    private static float ReduceAllFloat([ReadOnlyOperand] ref float sRef, int n, ReductionKind kind)
    {
        int i = 0;
        switch (kind)
        {
            case ReductionKind.Sum:
            {
                float acc = 0f;
#if NET5_0_OR_GREATER
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
                {
                    int w = System.Numerics.Vector<float>.Count;
                    var vAcc = System.Numerics.Vector<float>.Zero;
                    for (; i <= n - w; i += w)
                        vAcc += Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, i)));
                    acc = System.Numerics.Vector.Dot(vAcc, System.Numerics.Vector<float>.One);
                }
#endif
                for (; i < n; i++) acc += Unsafe.Add(ref sRef, i);
                return acc;
            }
            case ReductionKind.Product:
            {
                float acc = 1f;
                for (i = 0; i < n; i++) acc *= Unsafe.Add(ref sRef, i);
                return acc;
            }
            case ReductionKind.Min:
            {
                float acc = sRef;
                i = 1;
#if NET5_0_OR_GREATER
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
                {
                    int w = System.Numerics.Vector<float>.Count;
                    var vAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref sRef));
                    for (i = w; i <= n - w; i += w)
                        vAcc = System.Numerics.Vector.Min(vAcc, Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, i))));
                    acc = vAcc[0];
                    for (int lane = 1; lane < w; lane++) if (vAcc[lane] < acc) acc = vAcc[lane];
                }
#endif
                for (; i < n; i++) { float v = Unsafe.Add(ref sRef, i); if (v < acc) acc = v; }
                return acc;
            }
            case ReductionKind.Max:
            {
                float acc = sRef;
                i = 1;
#if NET5_0_OR_GREATER
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<float>.Count)
                {
                    int w = System.Numerics.Vector<float>.Count;
                    var vAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref sRef));
                    for (i = w; i <= n - w; i += w)
                        vAcc = System.Numerics.Vector.Max(vAcc, Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref sRef, i))));
                    acc = vAcc[0];
                    for (int lane = 1; lane < w; lane++) if (vAcc[lane] > acc) acc = vAcc[lane];
                }
#endif
                for (; i < n; i++) { float v = Unsafe.Add(ref sRef, i); if (v > acc) acc = v; }
                return acc;
            }
            default:
                throw new ArgumentException($"Unknown reduction kind {kind}.", nameof(kind));
        }
    }

    private static double ReduceAllDouble([ReadOnlyOperand] ref double sRef, int n, ReductionKind kind)
    {
        int i = 0;
        switch (kind)
        {
            case ReductionKind.Sum:
            {
                double acc = 0.0;
#if NET5_0_OR_GREATER
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
                {
                    int w = System.Numerics.Vector<double>.Count;
                    var vAcc = System.Numerics.Vector<double>.Zero;
                    for (; i <= n - w; i += w)
                        vAcc += Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, i)));
                    acc = System.Numerics.Vector.Dot(vAcc, System.Numerics.Vector<double>.One);
                }
#endif
                for (; i < n; i++) acc += Unsafe.Add(ref sRef, i);
                return acc;
            }
            case ReductionKind.Product:
            {
                double acc = 1.0;
                for (i = 0; i < n; i++) acc *= Unsafe.Add(ref sRef, i);
                return acc;
            }
            case ReductionKind.Min:
            {
                double acc = sRef;
                i = 1;
#if NET5_0_OR_GREATER
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
                {
                    int w = System.Numerics.Vector<double>.Count;
                    var vAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref sRef));
                    for (i = w; i <= n - w; i += w)
                        vAcc = System.Numerics.Vector.Min(vAcc, Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, i))));
                    acc = vAcc[0];
                    for (int lane = 1; lane < w; lane++) if (vAcc[lane] < acc) acc = vAcc[lane];
                }
#endif
                for (; i < n; i++) { double v = Unsafe.Add(ref sRef, i); if (v < acc) acc = v; }
                return acc;
            }
            case ReductionKind.Max:
            {
                double acc = sRef;
                i = 1;
#if NET5_0_OR_GREATER
                if (System.Numerics.Vector.IsHardwareAccelerated && n >= System.Numerics.Vector<double>.Count)
                {
                    int w = System.Numerics.Vector<double>.Count;
                    var vAcc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref sRef));
                    for (i = w; i <= n - w; i += w)
                        vAcc = System.Numerics.Vector.Max(vAcc, Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref sRef, i))));
                    acc = vAcc[0];
                    for (int lane = 1; lane < w; lane++) if (vAcc[lane] > acc) acc = vAcc[lane];
                }
#endif
                for (; i < n; i++) { double v = Unsafe.Add(ref sRef, i); if (v > acc) acc = v; }
                return acc;
            }
            default:
                throw new ArgumentException($"Unknown reduction kind {kind}.", nameof(kind));
        }
    }

    private static void ReduceAxisFloat([ReadOnlyOperand] ref float sRef, ref float dRef, int outer, int axisLen, int inner, ReductionKind kind)
    {
        if (inner == 1)
        {
            for (int o = 0; o < outer; o++)
                Unsafe.Add(ref dRef, o) = ReduceAllFloat(ref Unsafe.Add(ref sRef, o * axisLen), axisLen, kind);
            return;
        }
        for (int o = 0; o < outer; o++)
        {
            int oBase = o * axisLen * inner;
            int dBase = o * inner;
            for (int i = 0; i < inner; i++) Unsafe.Add(ref dRef, dBase + i) = Unsafe.Add(ref sRef, oBase + i);
            for (int a = 1; a < axisLen; a++)
            {
                int aBase = oBase + a * inner;
                switch (kind)
                {
                    case ReductionKind.Sum:
                        for (int i = 0; i < inner; i++) Unsafe.Add(ref dRef, dBase + i) += Unsafe.Add(ref sRef, aBase + i);
                        break;
                    case ReductionKind.Product:
                        for (int i = 0; i < inner; i++) Unsafe.Add(ref dRef, dBase + i) *= Unsafe.Add(ref sRef, aBase + i);
                        break;
                    case ReductionKind.Min:
                        for (int i = 0; i < inner; i++) { float v = Unsafe.Add(ref sRef, aBase + i); if (v < Unsafe.Add(ref dRef, dBase + i)) Unsafe.Add(ref dRef, dBase + i) = v; }
                        break;
                    case ReductionKind.Max:
                        for (int i = 0; i < inner; i++) { float v = Unsafe.Add(ref sRef, aBase + i); if (v > Unsafe.Add(ref dRef, dBase + i)) Unsafe.Add(ref dRef, dBase + i) = v; }
                        break;
                    default:
                        throw new ArgumentException($"Unknown reduction kind {kind}.", nameof(kind));
                }
            }
        }
    }

    private static void ReduceAxisDouble([ReadOnlyOperand] ref double sRef, ref double dRef, int outer, int axisLen, int inner, ReductionKind kind)
    {
        if (inner == 1)
        {
            for (int o = 0; o < outer; o++)
                Unsafe.Add(ref dRef, o) = ReduceAllDouble(ref Unsafe.Add(ref sRef, o * axisLen), axisLen, kind);
            return;
        }
        for (int o = 0; o < outer; o++)
        {
            int oBase = o * axisLen * inner;
            int dBase = o * inner;
            for (int i = 0; i < inner; i++) Unsafe.Add(ref dRef, dBase + i) = Unsafe.Add(ref sRef, oBase + i);
            for (int a = 1; a < axisLen; a++)
            {
                int aBase = oBase + a * inner;
                switch (kind)
                {
                    case ReductionKind.Sum:
                        for (int i = 0; i < inner; i++) Unsafe.Add(ref dRef, dBase + i) += Unsafe.Add(ref sRef, aBase + i);
                        break;
                    case ReductionKind.Product:
                        for (int i = 0; i < inner; i++) Unsafe.Add(ref dRef, dBase + i) *= Unsafe.Add(ref sRef, aBase + i);
                        break;
                    case ReductionKind.Min:
                        for (int i = 0; i < inner; i++) { double v = Unsafe.Add(ref sRef, aBase + i); if (v < Unsafe.Add(ref dRef, dBase + i)) Unsafe.Add(ref dRef, dBase + i) = v; }
                        break;
                    case ReductionKind.Max:
                        for (int i = 0; i < inner; i++) { double v = Unsafe.Add(ref sRef, aBase + i); if (v > Unsafe.Add(ref dRef, dBase + i)) Unsafe.Add(ref dRef, dBase + i) = v; }
                        break;
                    default:
                        throw new ArgumentException($"Unknown reduction kind {kind}.", nameof(kind));
                }
            }
        }
    }

    private static void ScanFloat([ReadOnlyOperand] ref float sRef, ref float dRef, int outer, int axisLen, int inner, ReductionKind kind, bool exclusive)
    {
        float id = kind switch { ReductionKind.Sum => 0f, ReductionKind.Product => 1f, ReductionKind.Min => float.MaxValue, ReductionKind.Max => float.MinValue, _ => 0f };
        for (int o = 0; o < outer; o++)
        {
            int oBase = o * axisLen * inner;
            for (int i = 0; i < inner; i++)
            {
                float acc = id;
                for (int a = 0; a < axisLen; a++)
                {
                    int idx = oBase + a * inner + i;
                    float v = Unsafe.Add(ref sRef, idx);
                    if (exclusive) Unsafe.Add(ref dRef, idx) = acc;
                    acc = kind switch
                    {
                        ReductionKind.Sum => acc + v,
                        ReductionKind.Product => acc * v,
                        ReductionKind.Min => v < acc ? v : acc,
                        ReductionKind.Max => v > acc ? v : acc,
                        _ => throw new ArgumentException($"Unknown reduction kind {kind}.", nameof(kind)),
                    };
                    if (!exclusive) Unsafe.Add(ref dRef, idx) = acc;
                }
            }
        }
    }

    private static void ScanDouble([ReadOnlyOperand] ref double sRef, ref double dRef, int outer, int axisLen, int inner, ReductionKind kind, bool exclusive)
    {
        double id = kind switch { ReductionKind.Sum => 0.0, ReductionKind.Product => 1.0, ReductionKind.Min => double.MaxValue, ReductionKind.Max => double.MinValue, _ => 0.0 };
        for (int o = 0; o < outer; o++)
        {
            int oBase = o * axisLen * inner;
            for (int i = 0; i < inner; i++)
            {
                double acc = id;
                for (int a = 0; a < axisLen; a++)
                {
                    int idx = oBase + a * inner + i;
                    double v = Unsafe.Add(ref sRef, idx);
                    if (exclusive) Unsafe.Add(ref dRef, idx) = acc;
                    acc = kind switch
                    {
                        ReductionKind.Sum => acc + v,
                        ReductionKind.Product => acc * v,
                        ReductionKind.Min => v < acc ? v : acc,
                        ReductionKind.Max => v > acc ? v : acc,
                        _ => throw new ArgumentException($"Unknown reduction kind {kind}.", nameof(kind)),
                    };
                    if (!exclusive) Unsafe.Add(ref dRef, idx) = acc;
                }
            }
        }
    }

    private static void ArgSortFloat([ReadOnlyOperand] ref float sRef, Span<int> idxSpan, int outer, int axisLen, int inner, bool descending)
    {
        var keys = ArrayPool<float>.Shared.Rent(axisLen);
        var idx = ArrayPool<int>.Shared.Rent(axisLen);
        try
        {
            for (int o = 0; o < outer; o++)
            {
                int oBase = o * axisLen * inner;
                for (int i = 0; i < inner; i++)
                {
                    for (int a = 0; a < axisLen; a++)
                    {
                        keys[a] = Unsafe.Add(ref sRef, oBase + a * inner + i);
                        idx[a] = a;
                    }
#if NET5_0_OR_GREATER
                    keys.AsSpan(0, axisLen).Sort(idx.AsSpan(0, axisLen));
#else
                    Array.Sort(keys, idx, 0, axisLen);
#endif
                    if (descending)
                    {
                        for (int a = 0; a < axisLen; a++)
                            idxSpan[oBase + a * inner + i] = idx[axisLen - 1 - a];
                    }
                    else
                    {
                        for (int a = 0; a < axisLen; a++)
                            idxSpan[oBase + a * inner + i] = idx[a];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(keys);
            ArrayPool<int>.Shared.Return(idx);
        }
    }

    private static void ArgSortDouble([ReadOnlyOperand] ref double sRef, Span<int> idxSpan, int outer, int axisLen, int inner, bool descending)
    {
        var keys = ArrayPool<double>.Shared.Rent(axisLen);
        var idx = ArrayPool<int>.Shared.Rent(axisLen);
        try
        {
            for (int o = 0; o < outer; o++)
            {
                int oBase = o * axisLen * inner;
                for (int i = 0; i < inner; i++)
                {
                    for (int a = 0; a < axisLen; a++)
                    {
                        keys[a] = Unsafe.Add(ref sRef, oBase + a * inner + i);
                        idx[a] = a;
                    }
#if NET5_0_OR_GREATER
                    keys.AsSpan(0, axisLen).Sort(idx.AsSpan(0, axisLen));
#else
                    Array.Sort(keys, idx, 0, axisLen);
#endif
                    if (descending)
                    {
                        for (int a = 0; a < axisLen; a++)
                            idxSpan[oBase + a * inner + i] = idx[axisLen - 1 - a];
                    }
                    else
                    {
                        for (int a = 0; a < axisLen; a++)
                            idxSpan[oBase + a * inner + i] = idx[a];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(keys);
            ArrayPool<int>.Shared.Return(idx);
        }
    }

    private static void SortAxisFloat(ref float sRef, int outer, int axisLen, int inner, bool descending)
    {
        var buf = ArrayPool<float>.Shared.Rent(axisLen);
        try
        {
            for (int o = 0; o < outer; o++)
            {
                int oBase = o * axisLen * inner;
                for (int i = 0; i < inner; i++)
                {
                    for (int a = 0; a < axisLen; a++) buf[a] = Unsafe.Add(ref sRef, oBase + a * inner + i);
#if NET5_0_OR_GREATER
                    buf.AsSpan(0, axisLen).Sort();
#else
                    Array.Sort(buf, 0, axisLen);
#endif
                    if (descending)
                    {
                        for (int a = 0; a < axisLen; a++) Unsafe.Add(ref sRef, oBase + a * inner + i) = buf[axisLen - 1 - a];
                    }
                    else
                    {
                        for (int a = 0; a < axisLen; a++) Unsafe.Add(ref sRef, oBase + a * inner + i) = buf[a];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buf);
        }
    }

    private static void SortAxisDouble(ref double sRef, int outer, int axisLen, int inner, bool descending)
    {
        var buf = ArrayPool<double>.Shared.Rent(axisLen);
        try
        {
            for (int o = 0; o < outer; o++)
            {
                int oBase = o * axisLen * inner;
                for (int i = 0; i < inner; i++)
                {
                    for (int a = 0; a < axisLen; a++) buf[a] = Unsafe.Add(ref sRef, oBase + a * inner + i);
#if NET5_0_OR_GREATER
                    buf.AsSpan(0, axisLen).Sort();
#else
                    Array.Sort(buf, 0, axisLen);
#endif
                    if (descending)
                    {
                        for (int a = 0; a < axisLen; a++) Unsafe.Add(ref sRef, oBase + a * inner + i) = buf[axisLen - 1 - a];
                    }
                    else
                    {
                        for (int a = 0; a < axisLen; a++) Unsafe.Add(ref sRef, oBase + a * inner + i) = buf[a];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(buf);
        }
    }
}
