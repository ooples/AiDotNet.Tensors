// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.NN.Parametrizations;

/// <summary>
/// Parametrization framework — wrap a parameter with a reparam (e.g.
/// "always positive" via exp, or "spectral-normalized" via power
/// iteration) and the wrapper transparently emits the parameterized
/// value on every forward call. Mirrors <c>torch.nn.utils.parametrize</c>.
///
/// <para>Lifecycle:
/// <list type="number">
///   <item><see cref="Parametrize{T}.Wrap"/> — bind a reparam to a parameter.</item>
///   <item><see cref="IParametrization{T}.Forward"/> — called every time the wrapped value is needed.</item>
///   <item><see cref="Parametrize{T}.Remove"/> — collapse the reparam into the underlying parameter; the wrapper goes away.</item>
/// </list>
/// </para>
/// </summary>
public interface IParametrization<T>
{
    /// <summary>Maps the underlying parameter to its reparameterized
    /// form. Called every forward pass that touches the parameter.</summary>
    Tensor<T> Forward(Tensor<T> raw);
}

/// <summary>Wrapper around a base parameter + a parametrization. The
/// effective tensor is <c>parametrization.Forward(Raw)</c>.</summary>
public sealed class ParametrizedParameter<T>
{
    /// <summary>The underlying raw tensor — the optimizer updates this
    /// directly, and the parametrization runs on top.</summary>
    public Tensor<T> Raw { get; private set; }

    /// <summary>The active parametrization. Replaceable via
    /// <see cref="Parametrize{T}.Wrap"/>.</summary>
    public IParametrization<T> Parametrization { get; private set; }

    internal ParametrizedParameter(Tensor<T> raw, IParametrization<T> parametrization)
    {
        Raw = raw;
        Parametrization = parametrization;
    }

    /// <summary>Returns the parameterized tensor —
    /// <c>parametrization.Forward(Raw)</c>.</summary>
    public Tensor<T> Forward() => Parametrization.Forward(Raw);
}

/// <summary>Static facade over the parametrization framework.</summary>
public static class Parametrize<T>
{
    /// <summary>Wrap <paramref name="raw"/> with <paramref name="parametrization"/>.
    /// Returns a <see cref="ParametrizedParameter{T}"/> that exposes
    /// <c>Forward()</c> for callers and keeps <c>Raw</c> available for
    /// optimizer updates.</summary>
    public static ParametrizedParameter<T> Wrap(Tensor<T> raw, IParametrization<T> parametrization)
    {
        if (raw is null) throw new ArgumentNullException(nameof(raw));
        if (parametrization is null) throw new ArgumentNullException(nameof(parametrization));
        return new ParametrizedParameter<T>(raw, parametrization);
    }

    /// <summary>Consolidate the parametrization into the raw tensor —
    /// equivalent to <c>parametrize.remove_parametrizations</c>. The
    /// wrapper becomes a plain <see cref="Tensor{T}"/> matching the
    /// last forward output.</summary>
    public static Tensor<T> Remove(ParametrizedParameter<T> wrapped)
        => wrapped.Forward();
}

/// <summary>Weight normalization — factors a tensor into direction
/// (<c>v / ||v||</c>) + magnitude <c>g</c> so the optimizer sees the
/// magnitude as a scalar variable. Mirrors
/// <c>torch.nn.utils.weight_norm</c>.</summary>
public sealed class WeightNorm<T> : IParametrization<T>
{
    /// <summary>Per-row magnitude scale <c>g</c>; broadcast against the
    /// direction vector at forward time.</summary>
    public Tensor<T> G { get; }

    /// <summary>Axis along which to compute the L2 norm.</summary>
    public int Dim { get; }

    /// <summary>Constructs a weight-norm parametrization. Initialises
    /// <see cref="G"/> from the input's per-row L2 norm.</summary>
    public WeightNorm(Tensor<T> initialV, int dim = 0)
    {
        if ((uint)dim > 1)
            throw new ArgumentOutOfRangeException(nameof(dim),
                "WeightNorm dim must be 0 or 1 for the rank-2 path.");
        Dim = dim;
        var ops = MathHelper.GetNumericOperations<T>();
        if (initialV.Rank != 2)
            throw new ArgumentException("WeightNorm currently supports rank-2 inputs only.", nameof(initialV));

        // Issue: previously `outer = _shape[1 - dim]`, which made
        // dim=0 produce one g per input column. The PyTorch
        // convention is one g per slice along `dim` — for dim=0 on
        // a [out, in] weight that's one g per output row. Fix to
        // outer = _shape[dim] / inner = _shape[1 - dim].
        int outer = initialV._shape[dim];
        int inner = initialV._shape[1 - dim];
        G = new Tensor<T>(new[] { outer });
        using var srcLease = initialV.Lease();
        var src = srcLease.Span;
        using var gSpanLease = G.LeaseWritable();
        var gSpan = gSpanLease.Span;
        for (int o = 0; o < outer; o++)
        {
            double n = 0;
            for (int i = 0; i < inner; i++)
            {
                int idx = dim == 0 ? o * inner + i : i * outer + o;
                double v = ops.ToDouble(src[idx]);
                n += v * v;
            }
            gSpan[o] = ops.FromDouble(Math.Sqrt(n));
        }
    }

    /// <inheritdoc/>
    public Tensor<T> Forward(Tensor<T> raw)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        if (raw.Rank != 2)
            throw new InvalidOperationException("WeightNorm forward: raw must be rank 2.");
        int outer = raw._shape[Dim];
        int inner = raw._shape[1 - Dim];
        if (outer != G.Length)
            throw new InvalidOperationException(
                $"WeightNorm: G length {G.Length} doesn't match raw axis {Dim} length {outer}.");
        if (typeof(T) == typeof(float)) return ForwardFloat(raw, outer, inner);
        if (typeof(T) == typeof(double)) return ForwardDouble(raw, outer, inner);

        var output = new Tensor<T>((int[])raw._shape.Clone());
        using var srcLease = raw.Lease();
        var src = srcLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        using var gSpanLease = G.Lease();
        var gSpan = gSpanLease.Span;
        for (int o = 0; o < outer; o++)
        {
            double n = 0;
            for (int i = 0; i < inner; i++)
            {
                int idx = Dim == 0 ? o * inner + i : i * outer + o;
                double v = ops.ToDouble(src[idx]);
                n += v * v;
            }
            double normInv = 1.0 / Math.Max(1e-12, Math.Sqrt(n));
            double g = ops.ToDouble(gSpan[o]);
            for (int i = 0; i < inner; i++)
            {
                int idx = Dim == 0 ? o * inner + i : i * outer + o;
                dst[idx] = ops.FromDouble(ops.ToDouble(src[idx]) * normInv * g);
            }
        }
        return output;
    }

    private Tensor<T> ForwardFloat(Tensor<T> raw, int outer, int inner)
    {
        var output = new Tensor<T>((int[])raw._shape.Clone());
        using var srcLease = raw.Lease();
        using var dstLease = output.LeaseWritable();
        using var gLease = G.Lease();
        ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span));
        ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gLease.Span));
        if (Dim == 0)
        {
            for (int o = 0; o < outer; o++)
            {
                int row = o * inner;
                double n = 0.0;
                for (int i = 0; i < inner; i++) { double v = Unsafe.Add(ref src, row + i); n += v * v; }
                double scale = Unsafe.Add(ref gRef, o) / Math.Max(1e-12, Math.Sqrt(n));
                for (int i = 0; i < inner; i++) Unsafe.Add(ref dst, row + i) = (float)(Unsafe.Add(ref src, row + i) * scale);
            }
        }
        else
        {
            for (int o = 0; o < outer; o++)
            {
                double n = 0.0;
                for (int i = 0; i < inner; i++) { double v = Unsafe.Add(ref src, i * outer + o); n += v * v; }
                double scale = Unsafe.Add(ref gRef, o) / Math.Max(1e-12, Math.Sqrt(n));
                for (int i = 0; i < inner; i++) Unsafe.Add(ref dst, i * outer + o) = (float)(Unsafe.Add(ref src, i * outer + o) * scale);
            }
        }
        return output;
    }

    private Tensor<T> ForwardDouble(Tensor<T> raw, int outer, int inner)
    {
        var output = new Tensor<T>((int[])raw._shape.Clone());
        using var srcLease = raw.Lease();
        using var dstLease = output.LeaseWritable();
        using var gLease = G.Lease();
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcLease.Span));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span));
        ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gLease.Span));
        if (Dim == 0)
        {
            for (int o = 0; o < outer; o++)
            {
                int row = o * inner;
                double n = 0.0;
                for (int i = 0; i < inner; i++) { double v = Unsafe.Add(ref src, row + i); n += v * v; }
                double scale = Unsafe.Add(ref gRef, o) / Math.Max(1e-12, Math.Sqrt(n));
                for (int i = 0; i < inner; i++) Unsafe.Add(ref dst, row + i) = Unsafe.Add(ref src, row + i) * scale;
            }
        }
        else
        {
            for (int o = 0; o < outer; o++)
            {
                double n = 0.0;
                for (int i = 0; i < inner; i++) { double v = Unsafe.Add(ref src, i * outer + o); n += v * v; }
                double scale = Unsafe.Add(ref gRef, o) / Math.Max(1e-12, Math.Sqrt(n));
                for (int i = 0; i < inner; i++) Unsafe.Add(ref dst, i * outer + o) = Unsafe.Add(ref src, i * outer + o) * scale;
            }
        }
        return output;
    }
}

/// <summary>Spectral normalization via power iteration. Each forward
/// runs <paramref name="iters"/> iterations of <c>u ← Wᵀv / ||Wᵀv||</c>
/// then divides W by its top singular value. Mirrors
/// <c>torch.nn.utils.spectral_norm</c>.</summary>
public sealed class SpectralNorm<T> : IParametrization<T>
{
    private readonly int _iters;
    private readonly IEngine _engine;
    private Tensor<T> _u;

    /// <summary>The most-recent estimated top singular vector. Updated
    /// in place each forward call.</summary>
    public Tensor<T> U => _u;

    /// <summary>Constructs spectral-norm with <paramref name="iters"/>
    /// power-iteration steps per forward.</summary>
    public SpectralNorm(int outFeatures, int iters = 1)
    {
        _iters = iters;
        _engine = new CpuEngine();
        var ops = MathHelper.GetNumericOperations<T>();
        _u = new Tensor<T>(new[] { outFeatures });
        using var spanLease = _u.LeaseWritable();
        var span = spanLease.Span;
        // Init u to a fixed vector (1, 0, …, 0) — converges from any
        // non-orthogonal start. Deterministic for tests.
        span[0] = ops.One;
    }

    /// <inheritdoc/>
    public Tensor<T> Forward(Tensor<T> raw)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        if (raw.Rank != 2)
            throw new InvalidOperationException("SpectralNorm forward: raw must be rank 2.");
        int outF = raw._shape[0];
        int inF = raw._shape[1];
        if (_u.Length != outF)
            throw new InvalidOperationException(
                $"SpectralNorm was initialised with outFeatures={_u.Length} but received a raw matrix " +
                $"with {outF} rows. Construct a fresh SpectralNorm per parameter shape.");

        if (typeof(T) == typeof(float)) return ForwardFloat(raw, outF, inF);
        if (typeof(T) == typeof(double)) return ForwardDouble(raw, outF, inF);

        var u = _u;
        Tensor<T> v = new Tensor<T>(new[] { inF });

        for (int iter = 0; iter < _iters; iter++)
        {
            // v = Wᵀu / ||Wᵀu||
            var rawT = _engine.TensorTranspose(raw);
            v = MatVec(rawT, u, ops, inF, outF);
            NormalizeInPlace(v, ops);
            // u = Wv / ||Wv||
            u = MatVec(raw, v, ops, outF, inF);
            NormalizeInPlace(u, ops);
        }
        _u = u;

        // Top singular value σ = uᵀWv (one inner product after the loop).
        double sigma = 0;
        using var rawSpanLease = raw.Lease();
        var rawSpan = rawSpanLease.Span;
        using var uSpanLease = u.Lease();
        var uSpan = uSpanLease.Span;
        using var vSpanLease = v.Lease();
        var vSpan = vSpanLease.Span;
        for (int o = 0; o < outF; o++)
            for (int i = 0; i < inF; i++)
                sigma += ops.ToDouble(uSpan[o]) * ops.ToDouble(rawSpan[o * inF + i]) * ops.ToDouble(vSpan[i]);

        if (sigma < 1e-12) sigma = 1.0;
        var output = new Tensor<T>((int[])raw._shape.Clone());
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < dst.Length; i++)
            dst[i] = ops.FromDouble(ops.ToDouble(rawSpan[i]) / sigma);
        return output;
    }

    private static Tensor<T> MatVec(Tensor<T> M, Tensor<T> v, Interfaces.INumericOperations<T> ops, int outDim, int inDim)
    {
        var output = new Tensor<T>(new[] { outDim });
        using var MspanLease = M.Lease();
        var Mspan = MspanLease.Span;
        using var vSpanLease = v.Lease();
        var vSpan = vSpanLease.Span;
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int r = 0; r < outDim; r++)
        {
            double acc = 0;
            for (int c = 0; c < inDim; c++)
                acc += ops.ToDouble(Mspan[r * inDim + c]) * ops.ToDouble(vSpan[c]);
            dst[r] = ops.FromDouble(acc);
        }
        return output;
    }

    private static void NormalizeInPlace(Tensor<T> t, Interfaces.INumericOperations<T> ops)
    {
        using var spanLease = t.LeaseWritable();
        var span = spanLease.Span;
        double n = 0;
        for (int i = 0; i < span.Length; i++)
        {
            double v = ops.ToDouble(span[i]);
            n += v * v;
        }
        n = Math.Max(1e-12, Math.Sqrt(n));
        for (int i = 0; i < span.Length; i++)
            span[i] = ops.FromDouble(ops.ToDouble(span[i]) / n);
    }

    private Tensor<T> ForwardFloat(Tensor<T> raw, int outF, int inF)
    {
        using var rawLease = raw.Lease();
        ref float rawRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rawLease.Span));
        double[] uBuf = ArrayPool<double>.Shared.Rent(outF);
        double[] vBuf = ArrayPool<double>.Shared.Rent(inF);
        Array.Clear(vBuf, 0, inF); // read by the sigma step even when iters == 0
        try
        {
            using (var uRead = _u.Lease())
            {
                ref float uR = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(uRead.Span));
                for (int o = 0; o < outF; o++) uBuf[o] = Unsafe.Add(ref uR, o);
            }
            for (int iter = 0; iter < _iters; iter++)
            {
                Array.Clear(vBuf, 0, inF);
                for (int o = 0; o < outF; o++)
                {
                    double uo = uBuf[o];
                    int row = o * inF;
                    for (int i = 0; i < inF; i++) vBuf[i] += Unsafe.Add(ref rawRef, row + i) * uo;
                }
                double vn = 0.0;
                for (int i = 0; i < inF; i++) vn += vBuf[i] * vBuf[i];
                double invVn = 1.0 / Math.Max(1e-12, Math.Sqrt(vn));
                for (int i = 0; i < inF; i++) vBuf[i] *= invVn;

                double un = 0.0;
                for (int o = 0; o < outF; o++)
                {
                    double acc = 0.0;
                    int row = o * inF;
                    for (int i = 0; i < inF; i++) acc += Unsafe.Add(ref rawRef, row + i) * vBuf[i];
                    uBuf[o] = acc;
                    un += acc * acc;
                }
                double invUn = 1.0 / Math.Max(1e-12, Math.Sqrt(un));
                for (int o = 0; o < outF; o++) uBuf[o] *= invUn;
            }
            using (var uWrite = _u.LeaseWritable())
            {
                ref float uW = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(uWrite.Span));
                for (int o = 0; o < outF; o++) Unsafe.Add(ref uW, o) = (float)uBuf[o];
            }
            double sigma = 0.0;
            for (int o = 0; o < outF; o++)
            {
                double uo = uBuf[o];
                int row = o * inF;
                double dot = 0.0;
                for (int i = 0; i < inF; i++) dot += Unsafe.Add(ref rawRef, row + i) * vBuf[i];
                sigma += uo * dot;
            }
            if (sigma < 1e-12) sigma = 1.0;
            double invSigma = 1.0 / sigma;
            var output = new Tensor<T>((int[])raw._shape.Clone());
            using var dstLease = output.LeaseWritable();
            ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span));
            int len = outF * inF;
            for (int i = 0; i < len; i++) Unsafe.Add(ref dstRef, i) = (float)(Unsafe.Add(ref rawRef, i) * invSigma);
            return output;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(uBuf);
            ArrayPool<double>.Shared.Return(vBuf);
        }
    }

    private Tensor<T> ForwardDouble(Tensor<T> raw, int outF, int inF)
    {
        using var rawLease = raw.Lease();
        ref double rawRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rawLease.Span));
        double[] uBuf = ArrayPool<double>.Shared.Rent(outF);
        double[] vBuf = ArrayPool<double>.Shared.Rent(inF);
        Array.Clear(vBuf, 0, inF); // read by the sigma step even when iters == 0
        try
        {
            using (var uRead = _u.Lease())
            {
                ref double uR = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(uRead.Span));
                for (int o = 0; o < outF; o++) uBuf[o] = Unsafe.Add(ref uR, o);
            }
            for (int iter = 0; iter < _iters; iter++)
            {
                Array.Clear(vBuf, 0, inF);
                for (int o = 0; o < outF; o++)
                {
                    double uo = uBuf[o];
                    int row = o * inF;
                    for (int i = 0; i < inF; i++) vBuf[i] += Unsafe.Add(ref rawRef, row + i) * uo;
                }
                double vn = 0.0;
                for (int i = 0; i < inF; i++) vn += vBuf[i] * vBuf[i];
                double invVn = 1.0 / Math.Max(1e-12, Math.Sqrt(vn));
                for (int i = 0; i < inF; i++) vBuf[i] *= invVn;

                double un = 0.0;
                for (int o = 0; o < outF; o++)
                {
                    double acc = 0.0;
                    int row = o * inF;
                    for (int i = 0; i < inF; i++) acc += Unsafe.Add(ref rawRef, row + i) * vBuf[i];
                    uBuf[o] = acc;
                    un += acc * acc;
                }
                double invUn = 1.0 / Math.Max(1e-12, Math.Sqrt(un));
                for (int o = 0; o < outF; o++) uBuf[o] *= invUn;
            }
            using (var uWrite = _u.LeaseWritable())
            {
                ref double uW = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(uWrite.Span));
                for (int o = 0; o < outF; o++) Unsafe.Add(ref uW, o) = uBuf[o];
            }
            double sigma = 0.0;
            for (int o = 0; o < outF; o++)
            {
                double uo = uBuf[o];
                int row = o * inF;
                double dot = 0.0;
                for (int i = 0; i < inF; i++) dot += Unsafe.Add(ref rawRef, row + i) * vBuf[i];
                sigma += uo * dot;
            }
            if (sigma < 1e-12) sigma = 1.0;
            double invSigma = 1.0 / sigma;
            var output = new Tensor<T>((int[])raw._shape.Clone());
            using var dstLease = output.LeaseWritable();
            ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span));
            int len = outF * inF;
            for (int i = 0; i < len; i++) Unsafe.Add(ref dstRef, i) = Unsafe.Add(ref rawRef, i) * invSigma;
            return output;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(uBuf);
            ArrayPool<double>.Shared.Return(vBuf);
        }
    }
}

/// <summary>Orthogonal parametrization via the Cayley transform —
/// <c>(I − A) · (I + A)^(-1)</c> where A is the skew-symmetrized raw.
/// Mirrors <c>torch.nn.utils.orthogonal</c>'s default Cayley path.
/// Matrix-exp variant is a follow-up gated on
/// <c>matrix_exp</c> from the linalg parity issue.</summary>
public sealed class OrthogonalParametrization<T> : IParametrization<T>
{
    /// <inheritdoc/>
    public Tensor<T> Forward(Tensor<T> raw)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        if (raw.Rank != 2 || raw._shape[0] != raw._shape[1])
            throw new InvalidOperationException("OrthogonalParametrization requires a square matrix.");
        int n = raw._shape[0];
        if (typeof(T) == typeof(float)) return ForwardFloat(raw, n);
        if (typeof(T) == typeof(double)) return ForwardDouble(raw, n);

        // Skew-symmetrize: A = (raw − rawᵀ) / 2.
        var A = new Tensor<T>(new[] { n, n });
        using var aSpanLease = A.LeaseWritable();
        var aSpan = aSpanLease.Span;
        using var srcLease = raw.Lease();
        var src = srcLease.Span;
        for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++)
            {
                double diff = (ops.ToDouble(src[r * n + c]) - ops.ToDouble(src[c * n + r])) * 0.5;
                aSpan[r * n + c] = ops.FromDouble(diff);
            }

        // Build (I + A) and (I − A).
        var iPlusA = new double[n * n];
        var iMinusA = new double[n * n];
        for (int r = 0; r < n; r++)
        {
            for (int c = 0; c < n; c++)
            {
                double a = ops.ToDouble(aSpan[r * n + c]);
                double diag = r == c ? 1.0 : 0.0;
                iPlusA[r * n + c] = diag + a;
                iMinusA[r * n + c] = diag - a;
            }
        }

        // Solve (I + A) · X = (I − A) for X via Gaussian elimination.
        // Result X = (I + A)^(-1) · (I − A) is orthogonal.
        var X = SolveGeneral(iPlusA, iMinusA, n);
        var output = new Tensor<T>(new[] { n, n });
        using var dstLease = output.LeaseWritable();
        var dst = dstLease.Span;
        for (int i = 0; i < X.Length; i++) dst[i] = ops.FromDouble(X[i]);
        return output;
    }

    private static double[] SolveGeneral(double[] A, double[] B, int n)
    {
        // Augment A | B and run partial-pivot Gaussian elimination.
        // Returns X = A^(-1) · B as a flat row-major matrix.
        var aug = new double[n * (2 * n)];
        for (int r = 0; r < n; r++)
        {
            for (int c = 0; c < n; c++) aug[r * (2 * n) + c] = A[r * n + c];
            for (int c = 0; c < n; c++) aug[r * (2 * n) + n + c] = B[r * n + c];
        }
        for (int p = 0; p < n; p++)
        {
            // Pivot row.
            int pivot = p;
            double pivotMag = Math.Abs(aug[p * (2 * n) + p]);
            for (int r = p + 1; r < n; r++)
            {
                double m = Math.Abs(aug[r * (2 * n) + p]);
                if (m > pivotMag) { pivotMag = m; pivot = r; }
            }
            if (pivotMag < 1e-12)
                throw new InvalidOperationException("OrthogonalParametrization: (I + A) is singular.");
            if (pivot != p)
            {
                for (int c = 0; c < 2 * n; c++)
                {
                    var tmp = aug[p * (2 * n) + c];
                    aug[p * (2 * n) + c] = aug[pivot * (2 * n) + c];
                    aug[pivot * (2 * n) + c] = tmp;
                }
            }
            double inv = 1.0 / aug[p * (2 * n) + p];
            for (int c = 0; c < 2 * n; c++) aug[p * (2 * n) + c] *= inv;
            for (int r = 0; r < n; r++)
            {
                if (r == p) continue;
                double factor = aug[r * (2 * n) + p];
                if (factor == 0) continue;
                for (int c = 0; c < 2 * n; c++)
                    aug[r * (2 * n) + c] -= factor * aug[p * (2 * n) + c];
            }
        }
        var result = new double[n * n];
        for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++)
                result[r * n + c] = aug[r * (2 * n) + n + c];
        return result;
    }

    private static void GaussJordanInPlace(double[] aug, int n)
    {
        int stride = 2 * n;
        for (int p = 0; p < n; p++)
        {
            int pivot = p;
            double pivotMag = Math.Abs(aug[p * stride + p]);
            for (int r = p + 1; r < n; r++)
            {
                double m = Math.Abs(aug[r * stride + p]);
                if (m > pivotMag) { pivotMag = m; pivot = r; }
            }
            if (pivotMag < 1e-12)
                throw new InvalidOperationException("OrthogonalParametrization: (I + A) is singular.");
            int pRow = p * stride;
            if (pivot != p)
            {
                int pivRow = pivot * stride;
                for (int c = p; c < stride; c++)
                {
                    double tmp = aug[pRow + c];
                    aug[pRow + c] = aug[pivRow + c];
                    aug[pivRow + c] = tmp;
                }
            }
            double inv = 1.0 / aug[pRow + p];
            aug[pRow + p] = 1.0;
            for (int c = p + 1; c < stride; c++) aug[pRow + c] *= inv;
            for (int r = 0; r < n; r++)
            {
                if (r == p) continue;
                int rRow = r * stride;
                double factor = aug[rRow + p];
                if (factor == 0.0) continue;
                aug[rRow + p] = 0.0;
                for (int c = p + 1; c < stride; c++)
                    aug[rRow + c] -= factor * aug[pRow + c];
            }
        }
    }

    private static Tensor<T> ForwardFloat(Tensor<T> raw, int n)
    {
        int stride = 2 * n;
        double[] aug = ArrayPool<double>.Shared.Rent(n * stride);
        try
        {
            using (var srcLease = raw.Lease())
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcLease.Span));
                for (int r = 0; r < n; r++)
                {
                    int aRow = r * stride;
                    for (int c = 0; c < n; c++)
                    {
                        double a = ((double)Unsafe.Add(ref src, r * n + c) - (double)Unsafe.Add(ref src, c * n + r)) * 0.5;
                        double diag = r == c ? 1.0 : 0.0;
                        aug[aRow + c] = diag + a;
                        aug[aRow + n + c] = diag - a;
                    }
                }
            }
            GaussJordanInPlace(aug, n);
            var output = new Tensor<T>(new[] { n, n });
            using var dstLease = output.LeaseWritable();
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int r = 0; r < n; r++)
            {
                int aRow = r * stride + n;
                int dRow = r * n;
                for (int c = 0; c < n; c++) Unsafe.Add(ref dst, dRow + c) = (float)aug[aRow + c];
            }
            return output;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(aug);
        }
    }

    private static Tensor<T> ForwardDouble(Tensor<T> raw, int n)
    {
        int stride = 2 * n;
        double[] aug = ArrayPool<double>.Shared.Rent(n * stride);
        try
        {
            using (var srcLease = raw.Lease())
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcLease.Span));
                for (int r = 0; r < n; r++)
                {
                    int aRow = r * stride;
                    for (int c = 0; c < n; c++)
                    {
                        double a = (Unsafe.Add(ref src, r * n + c) - Unsafe.Add(ref src, c * n + r)) * 0.5;
                        double diag = r == c ? 1.0 : 0.0;
                        aug[aRow + c] = diag + a;
                        aug[aRow + n + c] = diag - a;
                    }
                }
            }
            GaussJordanInPlace(aug, n);
            var output = new Tensor<T>(new[] { n, n });
            using var dstLease = output.LeaseWritable();
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstLease.Span));
            for (int r = 0; r < n; r++)
            {
                int aRow = r * stride + n;
                int dRow = r * n;
                for (int c = 0; c < n; c++) Unsafe.Add(ref dst, dRow + c) = aug[aRow + c];
            }
            return output;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(aug);
        }
    }
}
