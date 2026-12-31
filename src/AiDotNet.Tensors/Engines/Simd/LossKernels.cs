using System;
using AiDotNet.Tensors.Helpers;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// High-performance SIMD + multi-threaded CPU kernels for loss functions (forward and backward):
/// MSE, Huber, BCEWithLogits, CrossEntropy (sparse and dense), and KLDiv.
/// </summary>
internal static class LossKernels
{
    private const int ParallelElementThreshold = 65536;
    private const int MinElementsPerPartition = 32768;
    private const int ChunkSize = 256; // 1 KB for float, 2 KB for double — stays in L1 cache

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int GetPartitionCount(int length)
    {
        int maxThreads = Environment.ProcessorCount;
        int chunks = length / MinElementsPerPartition;
        if (chunks < 1) return 1;
        return chunks < maxThreads ? chunks : maxThreads;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // 1. MSE Loss (Forward & Backward)
    // ═══════════════════════════════════════════════════════════════════════

    public static unsafe float MseForwardFloat(float[] pred, float[] target, int len)
    {
        if (len <= 0) return 0f;
        if (len < ParallelElementThreshold)
        {
            fixed (float* p = pred, t = target)
                return (float)(MseSumSqFloatChunk(p, t, 0, len) / len);
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        double total = 0.0;
        object sync = new object();
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            double local;
            fixed (float* p = pred, t = target)
                local = MseSumSqFloatChunk(p, t, start, end);
            lock (sync) total += local;
        });
        return (float)(total / len);
    }

    private static unsafe double MseSumSqFloatChunk(float* p, float* t, int start, int end)
    {
        int i = start;
        double sum = 0.0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            int limit16 = end - 15;
            for (; i < limit16; i += 16)
            {
                var d0 = Avx.Subtract(Avx.LoadVector256(p + i), Avx.LoadVector256(t + i));
                var d1 = Avx.Subtract(Avx.LoadVector256(p + i + 8), Avx.LoadVector256(t + i + 8));
                if (Fma.IsSupported)
                {
                    acc0 = Fma.MultiplyAdd(d0, d0, acc0);
                    acc1 = Fma.MultiplyAdd(d1, d1, acc1);
                }
                else
                {
                    acc0 = Avx.Add(acc0, Avx.Multiply(d0, d0));
                    acc1 = Avx.Add(acc1, Avx.Multiply(d1, d1));
                }
            }
            int limit8 = end - 7;
            for (; i < limit8; i += 8)
            {
                var d0 = Avx.Subtract(Avx.LoadVector256(p + i), Avx.LoadVector256(t + i));
                acc0 = Fma.IsSupported ? Fma.MultiplyAdd(d0, d0, acc0) : Avx.Add(acc0, Avx.Multiply(d0, d0));
            }
            var acc = Avx.Add(acc0, acc1);
            sum += HorizontalSum(acc);
        }
#endif
        for (; i < end; i++)
        {
            float d = p[i] - t[i];
            sum += d * d;
        }
        return sum;
    }

    public static unsafe double MseForwardDouble(double[] pred, double[] target, int len)
    {
        if (len <= 0) return 0.0;
        if (len < ParallelElementThreshold)
        {
            fixed (double* p = pred, t = target)
                return MseSumSqDoubleChunk(p, t, 0, len) / len;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        double total = 0.0;
        object sync = new object();
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            double local;
            fixed (double* p = pred, t = target)
                local = MseSumSqDoubleChunk(p, t, start, end);
            lock (sync) total += local;
        });
        return total / len;
    }

    private static unsafe double MseSumSqDoubleChunk(double* p, double* t, int start, int end)
    {
        int i = start;
        double sum = 0.0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var acc = Vector256<double>.Zero;
            int limit4 = end - 3;
            for (; i < limit4; i += 4)
            {
                var d = Avx.Subtract(Avx.LoadVector256(p + i), Avx.LoadVector256(t + i));
                acc = Fma.IsSupported ? Fma.MultiplyAdd(d, d, acc) : Avx.Add(acc, Avx.Multiply(d, d));
            }
            sum += HorizontalSum(acc);
        }
#endif
        for (; i < end; i++)
        {
            double d = p[i] - t[i];
            sum += d * d;
        }
        return sum;
    }

    public static unsafe void MseBackwardFloat(float[] pred, float[] target, float[] grad, int len, float scale)
    {
        if (len <= 0) return;
        if (len < ParallelElementThreshold)
        {
            fixed (float* p = pred, t = target, g = grad)
                MseBackwardFloatChunk(p, t, g, 0, len, scale);
            return;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            fixed (float* p = pred, t = target, g = grad)
                MseBackwardFloatChunk(p, t, g, start, end, scale);
        });
    }

    private static unsafe void MseBackwardFloatChunk(float* p, float* t, float* g, int start, int end, float scale)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var vScale = Vector256.Create(scale);
            int limit8 = end - 7;
            for (; i < limit8; i += 8)
            {
                var d = Avx.Subtract(Avx.LoadVector256(p + i), Avx.LoadVector256(t + i));
                Avx.Store(g + i, Avx.Multiply(d, vScale));
            }
        }
#endif
        for (; i < end; i++)
            g[i] = (p[i] - t[i]) * scale;
    }

    public static unsafe void MseBackwardDouble(double[] pred, double[] target, double[] grad, int len, double scale)
    {
        if (len <= 0) return;
        if (len < ParallelElementThreshold)
        {
            fixed (double* p = pred, t = target, g = grad)
                MseBackwardDoubleChunk(p, t, g, 0, len, scale);
            return;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            fixed (double* p = pred, t = target, g = grad)
                MseBackwardDoubleChunk(p, t, g, start, end, scale);
        });
    }

    private static unsafe void MseBackwardDoubleChunk(double* p, double* t, double* g, int start, int end, double scale)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var vScale = Vector256.Create(scale);
            int limit4 = end - 3;
            for (; i < limit4; i += 4)
            {
                var d = Avx.Subtract(Avx.LoadVector256(p + i), Avx.LoadVector256(t + i));
                Avx.Store(g + i, Avx.Multiply(d, vScale));
            }
        }
#endif
        for (; i < end; i++)
            g[i] = (p[i] - t[i]) * scale;
    }

    // ═══════════════════════════════════════════════════════════════════════
    // 2. Huber Loss (Forward & Backward)
    // ═══════════════════════════════════════════════════════════════════════

    public static unsafe float HuberForwardFloat(float[] pred, float[] target, int len, float delta)
    {
        if (len <= 0) return 0f;
        if (len < ParallelElementThreshold)
        {
            fixed (float* p = pred, t = target)
                return (float)(HuberForwardFloatChunk(p, t, 0, len, delta) / len);
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        double total = 0.0;
        object sync = new object();
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            double local;
            fixed (float* p = pred, t = target)
                local = HuberForwardFloatChunk(p, t, start, end, delta);
            lock (sync) total += local;
        });
        return (float)(total / len);
    }

    private static unsafe double HuberForwardFloatChunk(float* p, float* t, int start, int end, float delta)
    {
        int i = start;
        double sum = 0.0;
        float halfDelta = 0.5f * delta;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var vSignMask = Vector256.Create(-0.0f);
            var vDelta = Vector256.Create(delta);
            var vHalf = Vector256.Create(0.5f);
            var vHalfDelta = Vector256.Create(halfDelta);
            var acc = Vector256<float>.Zero;
            int limit8 = end - 7;
            for (; i < limit8; i += 8)
            {
                var d = Avx.Subtract(Avx.LoadVector256(p + i), Avx.LoadVector256(t + i));
                var ad = Avx.AndNot(vSignMask, d);
                var mask = Avx.CompareLessThanOrEqual(ad, vDelta);
                var quad = Avx.Multiply(Avx.Multiply(vHalf, d), d);
                var lin = Avx.Multiply(vDelta, Avx.Subtract(ad, vHalfDelta));
                acc = Avx.Add(acc, Avx.BlendVariable(lin, quad, mask));
            }
            sum += HorizontalSum(acc);
        }
#endif
        for (; i < end; i++)
        {
            float d = p[i] - t[i];
            float ad = d >= 0f ? d : -d;
            sum += ad <= delta ? 0.5f * d * d : delta * (ad - halfDelta);
        }
        return sum;
    }

    public static unsafe double HuberForwardDouble(double[] pred, double[] target, int len, double delta)
    {
        if (len <= 0) return 0.0;
        if (len < ParallelElementThreshold)
        {
            fixed (double* p = pred, t = target)
                return HuberForwardDoubleChunk(p, t, 0, len, delta) / len;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        double total = 0.0;
        object sync = new object();
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            double local;
            fixed (double* p = pred, t = target)
                local = HuberForwardDoubleChunk(p, t, start, end, delta);
            lock (sync) total += local;
        });
        return total / len;
    }

    private static unsafe double HuberForwardDoubleChunk(double* p, double* t, int start, int end, double delta)
    {
        int i = start;
        double sum = 0.0;
        double halfDelta = 0.5 * delta;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var vSignMask = Vector256.Create(-0.0);
            var vDelta = Vector256.Create(delta);
            var vHalf = Vector256.Create(0.5);
            var vHalfDelta = Vector256.Create(halfDelta);
            var acc = Vector256<double>.Zero;
            int limit4 = end - 3;
            for (; i < limit4; i += 4)
            {
                var d = Avx.Subtract(Avx.LoadVector256(p + i), Avx.LoadVector256(t + i));
                var ad = Avx.AndNot(vSignMask, d);
                var mask = Avx.CompareLessThanOrEqual(ad, vDelta);
                var quad = Avx.Multiply(Avx.Multiply(vHalf, d), d);
                var lin = Avx.Multiply(vDelta, Avx.Subtract(ad, vHalfDelta));
                acc = Avx.Add(acc, Avx.BlendVariable(lin, quad, mask));
            }
            sum += HorizontalSum(acc);
        }
#endif
        for (; i < end; i++)
        {
            double d = p[i] - t[i];
            double ad = Math.Abs(d);
            sum += ad <= delta ? 0.5 * d * d : delta * (ad - halfDelta);
        }
        return sum;
    }

    public static unsafe void HuberBackwardFloat(float[] pred, float[] target, float[] grad, int len, float delta, float scale)
    {
        if (len <= 0) return;
        if (len < ParallelElementThreshold)
        {
            fixed (float* p = pred, t = target, g = grad)
                HuberBackwardFloatChunk(p, t, g, 0, len, delta, scale);
            return;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            fixed (float* p = pred, t = target, g = grad)
                HuberBackwardFloatChunk(p, t, g, start, end, delta, scale);
        });
    }

    private static unsafe void HuberBackwardFloatChunk(float* p, float* t, float* g, int start, int end, float delta, float scale)
    {
        int i = start;
        float negDelta = -delta;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var vDelta = Vector256.Create(delta);
            var vNegDelta = Vector256.Create(negDelta);
            var vScale = Vector256.Create(scale);
            int limit8 = end - 7;
            for (; i < limit8; i += 8)
            {
                var d = Avx.Subtract(Avx.LoadVector256(p + i), Avx.LoadVector256(t + i));
                var clamped = Avx.Min(Avx.Max(d, vNegDelta), vDelta);
                Avx.Store(g + i, Avx.Multiply(clamped, vScale));
            }
        }
#endif
        for (; i < end; i++)
        {
            float d = p[i] - t[i];
            if (d > delta) d = delta;
            else if (d < negDelta) d = negDelta;
            g[i] = d * scale;
        }
    }

    public static unsafe void HuberBackwardDouble(double[] pred, double[] target, double[] grad, int len, double delta, double scale)
    {
        if (len <= 0) return;
        if (len < ParallelElementThreshold)
        {
            fixed (double* p = pred, t = target, g = grad)
                HuberBackwardDoubleChunk(p, t, g, 0, len, delta, scale);
            return;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            fixed (double* p = pred, t = target, g = grad)
                HuberBackwardDoubleChunk(p, t, g, start, end, delta, scale);
        });
    }

    private static unsafe void HuberBackwardDoubleChunk(double* p, double* t, double* g, int start, int end, double delta, double scale)
    {
        int i = start;
        double negDelta = -delta;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var vDelta = Vector256.Create(delta);
            var vNegDelta = Vector256.Create(negDelta);
            var vScale = Vector256.Create(scale);
            int limit4 = end - 3;
            for (; i < limit4; i += 4)
            {
                var d = Avx.Subtract(Avx.LoadVector256(p + i), Avx.LoadVector256(t + i));
                var clamped = Avx.Min(Avx.Max(d, vNegDelta), vDelta);
                Avx.Store(g + i, Avx.Multiply(clamped, vScale));
            }
        }
#endif
        for (; i < end; i++)
        {
            double d = p[i] - t[i];
            if (d > delta) d = delta;
            else if (d < negDelta) d = negDelta;
            g[i] = d * scale;
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // 3. BCEWithLogits Loss (Forward & Backward)
    // ═══════════════════════════════════════════════════════════════════════

    public static unsafe float BceWithLogitsForwardFloat(float[] logits, float[] targets, int len)
    {
        if (len <= 0) return 0f;
        if (len < ParallelElementThreshold)
        {
            fixed (float* x = logits, t = targets)
                return (float)(BceWithLogitsForwardFloatChunk(x, t, 0, len) / len);
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        double total = 0.0;
        object sync = new object();
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            double local;
            fixed (float* x = logits, t = targets)
                local = BceWithLogitsForwardFloatChunk(x, t, start, end);
            lock (sync) total += local;
        });
        return (float)(total / len);
    }

    private static unsafe double BceWithLogitsForwardFloatChunk(float* x, float* t, int start, int end)
    {
        float* buf = stackalloc float[ChunkSize];
        double sum = 0.0;
        int pos = start;
        while (pos < end)
        {
            int count = Math.Min(ChunkSize, end - pos);
            float* xp = x + pos;
            float* tp = t + pos;

            // buf[k] = -|x[k]|
            int k = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vSignMask = Vector256.Create(-0.0f);
                int limit8 = count - 7;
                for (; k < limit8; k += 8)
                {
                    var vx = Avx.LoadVector256(xp + k);
                    Avx.Store(buf + k, Avx.Or(vx, vSignMask)); // -|x|
                }
            }
#endif
            for (; k < count; k++)
                buf[k] = xp[k] >= 0f ? -xp[k] : xp[k];

            // buf = exp(-|x|)
            SimdKernels.ExpUnsafe(buf, buf, count);

            // buf = 1 + exp(-|x|)
            k = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vOne = Vector256.Create(1.0f);
                int limit8 = count - 7;
                for (; k < limit8; k += 8)
                    Avx.Store(buf + k, Avx.Add(vOne, Avx.LoadVector256(buf + k)));
            }
#endif
            for (; k < count; k++)
                buf[k] += 1.0f;

            // buf = log(1 + exp(-|x|))
            SimdKernels.LogUnsafe(buf, buf, count);

            // sum += max(x, 0) - x * t + buf
            k = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vZero = Vector256<float>.Zero;
                var acc = Vector256<float>.Zero;
                int limit8 = count - 7;
                for (; k < limit8; k += 8)
                {
                    var vx = Avx.LoadVector256(xp + k);
                    var vt = Avx.LoadVector256(tp + k);
                    var vLog = Avx.LoadVector256(buf + k);
                    var vMax = Avx.Max(vx, vZero);
                    var vTerm = Avx.Add(Avx.Subtract(vMax, Avx.Multiply(vx, vt)), vLog);
                    acc = Avx.Add(acc, vTerm);
                }
                sum += HorizontalSum(acc);
            }
#endif
            for (; k < count; k++)
            {
                float xi = xp[k];
                sum += (xi > 0f ? xi : 0f) - xi * tp[k] + buf[k];
            }
            pos += count;
        }
        return sum;
    }

    public static unsafe double BceWithLogitsForwardDouble(double[] logits, double[] targets, int len)
    {
        if (len <= 0) return 0.0;
        if (len < ParallelElementThreshold)
        {
            fixed (double* x = logits, t = targets)
                return BceWithLogitsForwardDoubleChunk(x, t, 0, len) / len;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        double total = 0.0;
        object sync = new object();
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            double local;
            fixed (double* x = logits, t = targets)
                local = BceWithLogitsForwardDoubleChunk(x, t, start, end);
            lock (sync) total += local;
        });
        return total / len;
    }

    private static unsafe double BceWithLogitsForwardDoubleChunk(double* x, double* t, int start, int end)
    {
        double sum = 0.0;
        for (int i = start; i < end; i++)
        {
            double xi = x[i];
            sum += (xi > 0.0 ? xi : 0.0) - xi * t[i] + Math.Log(1.0 + Math.Exp(-Math.Abs(xi)));
        }
        return sum;
    }

    public static unsafe void BceWithLogitsBackwardFloat(float[] logits, float[] targets, float[] grad, int len, float scale)
    {
        if (len <= 0) return;
        if (len < ParallelElementThreshold)
        {
            fixed (float* x = logits, t = targets, g = grad)
                BceWithLogitsBackwardFloatChunk(x, t, g, 0, len, scale);
            return;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            fixed (float* x = logits, t = targets, g = grad)
                BceWithLogitsBackwardFloatChunk(x, t, g, start, end, scale);
        });
    }

    private static unsafe void BceWithLogitsBackwardFloatChunk(float* x, float* t, float* g, int start, int end, float scale)
    {
        int pos = start;
        while (pos < end)
        {
            int count = Math.Min(ChunkSize, end - pos);
            float* xp = x + pos;
            float* tp = t + pos;
            float* gp = g + pos;

            // gp = sigmoid(xp) in-place in L1 cache
            SimdKernels.SigmoidUnsafe(xp, gp, count);

            // gp = (gp - tp) * scale
            int k = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vScale = Vector256.Create(scale);
                int limit8 = count - 7;
                for (; k < limit8; k += 8)
                {
                    var vs = Avx.LoadVector256(gp + k);
                    var vt = Avx.LoadVector256(tp + k);
                    Avx.Store(gp + k, Avx.Multiply(Avx.Subtract(vs, vt), vScale));
                }
            }
#endif
            for (; k < count; k++)
                gp[k] = (gp[k] - tp[k]) * scale;

            pos += count;
        }
    }

    public static unsafe void BceWithLogitsBackwardDouble(double[] logits, double[] targets, double[] grad, int len, double scale)
    {
        if (len <= 0) return;
        if (len < ParallelElementThreshold)
        {
            fixed (double* x = logits, t = targets, g = grad)
                BceWithLogitsBackwardDoubleChunk(x, t, g, 0, len, scale);
            return;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            fixed (double* x = logits, t = targets, g = grad)
                BceWithLogitsBackwardDoubleChunk(x, t, g, start, end, scale);
        });
    }

    private static unsafe void BceWithLogitsBackwardDoubleChunk(double* x, double* t, double* g, int start, int end, double scale)
    {
        for (int i = start; i < end; i++)
        {
            double sig = 1.0 / (1.0 + Math.Exp(-x[i]));
            g[i] = (sig - t[i]) * scale;
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // 4. CrossEntropy Loss (Forward & Backward — Sparse & Dense)
    // ═══════════════════════════════════════════════════════════════════════

    public static unsafe float CrossEntropyForwardFloat([ReadOnlyOperand] float[] logits, [ReadOnlyOperand] float[] targets, int batchSize, int numClasses, bool sparse)
    {
        if (batchSize <= 0 || numClasses <= 0) return 0f;
        long totalElems = (long)batchSize * numClasses;
        if (batchSize < 32 || totalElems < ParallelElementThreshold)
        {
            double sum = 0.0;
            fixed (float* lPtr = logits, tPtr = targets)
            {
                for (int b = 0; b < batchSize; b++)
                    sum += CrossEntropyForwardRowFloat(lPtr + b * numClasses, tPtr, b, numClasses, sparse);
            }
            return (float)(sum / batchSize);
        }

        double total = 0.0;
        object sync = new object();
        Parallel.For(0, batchSize, () => 0.0, (b, _, local) =>
        {
            fixed (float* lPtr = logits, tPtr = targets)
                return local + CrossEntropyForwardRowFloat(lPtr + b * numClasses, tPtr, b, numClasses, sparse);
        }, local => { lock (sync) total += local; });
        return (float)(total / batchSize);
    }

    private static unsafe double CrossEntropyForwardRowFloat([ReadOnlyOperand] float* row, [ReadOnlyOperand] float* targets, int b, int numClasses, bool sparse)
    {
        float maxVal = SimdKernels.MaxUnsafe(row, numClasses);
        float* buf = stackalloc float[ChunkSize];
        double sumExp = 0.0;
        int c = 0;
        while (c < numClasses)
        {
            int count = Math.Min(ChunkSize, numClasses - c);
            int k = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vMax = Vector256.Create(maxVal);
                int limit8 = count - 7;
                for (; k < limit8; k += 8)
                    Avx.Store(buf + k, Avx.Subtract(Avx.LoadVector256(row + c + k), vMax));
            }
#endif
            for (; k < count; k++)
                buf[k] = row[c + k] - maxVal;

            SimdKernels.ExpUnsafe(buf, buf, count);
            sumExp += SimdKernels.SumUnsafe(buf, count);
            c += count;
        }

        double logSumExp = maxVal + Math.Log(sumExp);
        if (sparse)
        {
            int targetClass = (int)targets[b];
            if ((uint)targetClass >= (uint)numClasses)
                throw new ArgumentOutOfRangeException(nameof(targets), $"Target class {targetClass} is out of range [0, {numClasses}).");
            return -(row[targetClass] - logSumExp);
        }
        else
        {
            float* tRow = targets + b * numClasses;
            double loss = 0.0;
            float logSumExpOffsetF = (float)Math.Log(sumExp);
            float maxValF = (float)maxVal;
            int i = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vZero = Vector256<float>.Zero;
                var vLogSumExpOffset = Vector256.Create(logSumExpOffsetF);
                var vMax = Vector256.Create(maxValF);
                var acc = Vector256<float>.Zero;
                int limit8 = numClasses - 7;
                for (; i < limit8; i += 8)
                {
                    var vt = Avx.LoadVector256(tRow + i);
                    var mask = Avx.CompareGreaterThan(vt, vZero);
                    var vx = Avx.LoadVector256(row + i);
                    var term = Avx.Multiply(vt, Avx.Subtract(vLogSumExpOffset, Avx.Subtract(vx, vMax)));
                    acc = Avx.Add(acc, Avx.And(term, mask));
                }
                loss += HorizontalSum(acc);
            }
#endif
            for (; i < numClasses; i++)
            {
                float tv = tRow[i];
                if (tv > 0f)
                    loss += tv * (logSumExp - row[i]);
            }
            return loss;
        }
    }

    public static unsafe double CrossEntropyForwardDouble([ReadOnlyOperand] double[] logits, [ReadOnlyOperand] double[] targets, int batchSize, int numClasses, bool sparse)
    {
        if (batchSize <= 0 || numClasses <= 0) return 0.0;
        long totalElems = (long)batchSize * numClasses;
        if (batchSize < 32 || totalElems < ParallelElementThreshold)
        {
            double sum = 0.0;
            fixed (double* lPtr = logits, tPtr = targets)
            {
                for (int b = 0; b < batchSize; b++)
                    sum += CrossEntropyForwardRowDouble(lPtr + b * numClasses, tPtr, b, numClasses, sparse);
            }
            return sum / batchSize;
        }

        double total = 0.0;
        object sync = new object();
        Parallel.For(0, batchSize, () => 0.0, (b, _, local) =>
        {
            fixed (double* lPtr = logits, tPtr = targets)
                return local + CrossEntropyForwardRowDouble(lPtr + b * numClasses, tPtr, b, numClasses, sparse);
        }, local => { lock (sync) total += local; });
        return total / batchSize;
    }

    private static unsafe double CrossEntropyForwardRowDouble([ReadOnlyOperand] double* row, [ReadOnlyOperand] double* targets, int b, int numClasses, bool sparse)
    {
        double maxVal = SimdKernels.MaxUnsafe(row, numClasses);
        double sumExp = 0.0;
        for (int c = 0; c < numClasses; c++)
            sumExp += Math.Exp(row[c] - maxVal);
        double logSumExp = maxVal + Math.Log(sumExp);
        if (sparse)
        {
            int targetClass = (int)targets[b];
            if ((uint)targetClass >= (uint)numClasses)
                throw new ArgumentOutOfRangeException(nameof(targets), $"Target class {targetClass} is out of range [0, {numClasses}).");
            return -(row[targetClass] - logSumExp);
        }
        else
        {
            double* tRow = targets + b * numClasses;
            double loss = 0.0;
            for (int c = 0; c < numClasses; c++)
            {
                double tv = tRow[c];
                if (tv > 0.0)
                    loss += tv * (logSumExp - row[c]);
            }
            return loss;
        }
    }

    public static unsafe void CrossEntropyBackwardFloat(
        float[] logits, float[] targets, float[] grad, int batchSize, int numClasses, bool sparse, double scale)
    {
        if (batchSize <= 0 || numClasses <= 0) return;
        long totalElems = (long)batchSize * numClasses;
        if (batchSize < 32 || totalElems < ParallelElementThreshold)
        {
            fixed (float* lPtr = logits, tPtr = targets, gPtr = grad)
            {
                for (int b = 0; b < batchSize; b++)
                    CrossEntropyBackwardRowFloat(lPtr + b * numClasses, tPtr, gPtr + b * numClasses, b, numClasses, sparse, scale);
            }
            return;
        }

        Parallel.For(0, batchSize, b =>
        {
            fixed (float* lPtr = logits, tPtr = targets, gPtr = grad)
                CrossEntropyBackwardRowFloat(lPtr + b * numClasses, tPtr, gPtr + b * numClasses, b, numClasses, sparse, scale);
        });
    }

    private static unsafe void CrossEntropyBackwardRowFloat(
        float* row, float* targets, float* gradRow, int b, int numClasses, bool sparse, double scale)
    {
        // Validate sparse target before doing work
        int targetClass = 0;
        if (sparse)
        {
            targetClass = (int)targets[b];
            if ((uint)targetClass >= (uint)numClasses)
                throw new ArgumentOutOfRangeException(nameof(targets),
                    $"CrossEntropyLossBackward: target class {targetClass} is out of range [0, {numClasses}).");
        }

        // 1. max
        float maxVal = SimdKernels.MaxUnsafe(row, numClasses);

        // 2. gradRow[c] = row[c] - maxVal
        int c = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var vMax = Vector256.Create(maxVal);
            int limit8 = numClasses - 7;
            for (; c < limit8; c += 8)
                Avx.Store(gradRow + c, Avx.Subtract(Avx.LoadVector256(row + c), vMax));
        }
#endif
        for (; c < numClasses; c++)
            gradRow[c] = row[c] - maxVal;

        // 3. gradRow = exp(gradRow) in-place, then sum
        SimdKernels.ExpUnsafe(gradRow, gradRow, numClasses);
        double sumExp = SimdKernels.SumUnsafe(gradRow, numClasses);

        float scaleF = (float)scale;
        if (sparse)
        {
            float invSumScale = (float)(scale / sumExp);
            c = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vInv = Vector256.Create(invSumScale);
                int limit8 = numClasses - 7;
                for (; c < limit8; c += 8)
                    Avx.Store(gradRow + c, Avx.Multiply(Avx.LoadVector256(gradRow + c), vInv));
            }
#endif
            for (; c < numClasses; c++)
                gradRow[c] *= invSumScale;

            gradRow[targetClass] -= scaleF;
        }
        else
        {
            float* tRow = targets + b * numClasses;
            double targetSum = 0.0;
            c = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vZero = Vector256<float>.Zero;
                var acc = Vector256<float>.Zero;
                int limit8 = numClasses - 7;
                for (; c < limit8; c += 8)
                {
                    var vt = Avx.LoadVector256(tRow + c);
                    acc = Avx.Add(acc, Avx.Max(vt, vZero));
                }
                targetSum += HorizontalSum(acc);
            }
#endif
            for (; c < numClasses; c++)
            {
                float tv = tRow[c];
                if (tv > 0f) targetSum += tv;
            }

            float invSumScale = (float)(scale * targetSum / sumExp);
            c = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vZero = Vector256<float>.Zero;
                var vInv = Vector256.Create(invSumScale);
                var vScale = Vector256.Create(scaleF);
                int limit8 = numClasses - 7;
                for (; c < limit8; c += 8)
                {
                    var vg = Avx.Multiply(Avx.LoadVector256(gradRow + c), vInv);
                    var vt = Avx.Max(Avx.LoadVector256(tRow + c), vZero);
                    Avx.Store(gradRow + c, Avx.Subtract(vg, Avx.Multiply(vt, vScale)));
                }
            }
#endif
            for (; c < numClasses; c++)
            {
                float g = gradRow[c] * invSumScale;
                float tv = tRow[c];
                if (tv > 0f) g -= tv * scaleF;
                gradRow[c] = g;
            }
        }
    }

    public static unsafe void CrossEntropyBackwardDouble(
        double[] logits, double[] targets, double[] grad, int batchSize, int numClasses, bool sparse, double scale)
    {
        if (batchSize <= 0 || numClasses <= 0) return;
        long totalElems = (long)batchSize * numClasses;
        if (batchSize < 32 || totalElems < ParallelElementThreshold)
        {
            fixed (double* lPtr = logits, tPtr = targets, gPtr = grad)
            {
                for (int b = 0; b < batchSize; b++)
                    CrossEntropyBackwardRowDouble(lPtr + b * numClasses, tPtr, gPtr + b * numClasses, b, numClasses, sparse, scale);
            }
            return;
        }

        Parallel.For(0, batchSize, b =>
        {
            fixed (double* lPtr = logits, tPtr = targets, gPtr = grad)
                CrossEntropyBackwardRowDouble(lPtr + b * numClasses, tPtr, gPtr + b * numClasses, b, numClasses, sparse, scale);
        });
    }

    private static unsafe void CrossEntropyBackwardRowDouble(
        double* row, double* targets, double* gradRow, int b, int numClasses, bool sparse, double scale)
    {
        int targetClass = 0;
        if (sparse)
        {
            targetClass = (int)targets[b];
            if ((uint)targetClass >= (uint)numClasses)
                throw new ArgumentOutOfRangeException(nameof(targets),
                    $"CrossEntropyLossBackward: target class {targetClass} is out of range [0, {numClasses}).");
        }

        double maxVal = SimdKernels.MaxUnsafe(row, numClasses);
        double sumExp = 0.0;
        for (int c = 0; c < numClasses; c++)
        {
            double e = Math.Exp(row[c] - maxVal);
            gradRow[c] = e;
            sumExp += e;
        }

        double invSum = 1.0 / sumExp;
        if (sparse)
        {
            for (int c = 0; c < numClasses; c++)
            {
                double g = gradRow[c] * invSum;
                if (c == targetClass) g -= 1.0;
                gradRow[c] = g * scale;
            }
        }
        else
        {
            double* tRow = targets + b * numClasses;
            double targetSum = 0.0;
            for (int c = 0; c < numClasses; c++)
            {
                double tv = tRow[c];
                if (tv > 0.0) targetSum += tv;
            }
            for (int c = 0; c < numClasses; c++)
            {
                double g = (gradRow[c] * invSum) * targetSum;
                double tv = tRow[c];
                if (tv > 0.0) g -= tv;
                gradRow[c] = g * scale;
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // 5. KLDiv Loss (Forward & Backward)
    // ═══════════════════════════════════════════════════════════════════════

    public static unsafe float KlDivForwardFloat(float[] input, float[] target, int len)
    {
        if (len <= 0) return 0f;
        if (len < ParallelElementThreshold)
        {
            fixed (float* x = input, t = target)
                return (float)(KlDivForwardFloatChunk(x, t, 0, len) / len);
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        double total = 0.0;
        object sync = new object();
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            double local;
            fixed (float* x = input, t = target)
                local = KlDivForwardFloatChunk(x, t, start, end);
            lock (sync) total += local;
        });
        return (float)(total / len);
    }

    private static unsafe double KlDivForwardFloatChunk(float* x, float* t, int start, int end)
    {
        float* buf = stackalloc float[ChunkSize];
        double sum = 0.0;
        int pos = start;
        while (pos < end)
        {
            int count = Math.Min(ChunkSize, end - pos);
            float* xp = x + pos;
            float* tp = t + pos;

            // buf[k] = max(t[k], 1e-38f) so LogUnsafe never sees <= 0
            int k = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vMin = Vector256.Create(1e-38f);
                int limit8 = count - 7;
                for (; k < limit8; k += 8)
                    Avx.Store(buf + k, Avx.Max(Avx.LoadVector256(tp + k), vMin));
            }
#endif
            for (; k < count; k++)
                buf[k] = tp[k] > 1e-38f ? tp[k] : 1e-38f;

            SimdKernels.LogUnsafe(buf, buf, count);

            // sum += (t > 0) ? t * (log(t) - x) : 0
            k = 0;
#if NET5_0_OR_GREATER
            if (Avx2.IsSupported)
            {
                var vZero = Vector256<float>.Zero;
                var acc = Vector256<float>.Zero;
                int limit8 = count - 7;
                for (; k < limit8; k += 8)
                {
                    var vt = Avx.LoadVector256(tp + k);
                    var mask = Avx.CompareGreaterThan(vt, vZero);
                    var vx = Avx.LoadVector256(xp + k);
                    var vLog = Avx.LoadVector256(buf + k);
                    var term = Avx.Multiply(vt, Avx.Subtract(vLog, vx));
                    acc = Avx.Add(acc, Avx.And(term, mask));
                }
                sum += HorizontalSum(acc);
            }
#endif
            for (; k < count; k++)
            {
                float tv = tp[k];
                if (tv > 0f)
                    sum += tv * (buf[k] - xp[k]);
            }
            pos += count;
        }
        return sum;
    }

    public static unsafe double KlDivForwardDouble(double[] input, double[] target, int len)
    {
        if (len <= 0) return 0.0;
        if (len < ParallelElementThreshold)
        {
            fixed (double* x = input, t = target)
                return KlDivForwardDoubleChunk(x, t, 0, len) / len;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        double total = 0.0;
        object sync = new object();
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            double local;
            fixed (double* x = input, t = target)
                local = KlDivForwardDoubleChunk(x, t, start, end);
            lock (sync) total += local;
        });
        return total / len;
    }

    private static unsafe double KlDivForwardDoubleChunk(double* x, double* t, int start, int end)
    {
        double sum = 0.0;
        for (int i = start; i < end; i++)
        {
            double tv = t[i];
            if (tv > 0.0)
                sum += tv * (Math.Log(tv) - x[i]);
        }
        return sum;
    }

    public static unsafe void KlDivBackwardFloat(float[] target, float[] grad, int len, float scale)
    {
        if (len <= 0) return;
        if (len < ParallelElementThreshold)
        {
            fixed (float* t = target, g = grad)
                ScaleFloatChunk(t, g, 0, len, scale);
            return;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            fixed (float* t = target, g = grad)
                ScaleFloatChunk(t, g, start, end, scale);
        });
    }

    private static unsafe void ScaleFloatChunk(float* src, float* dst, int start, int end, float scale)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var vScale = Vector256.Create(scale);
            int limit8 = end - 7;
            for (; i < limit8; i += 8)
                Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(src + i), vScale));
        }
#endif
        for (; i < end; i++)
            dst[i] = src[i] * scale;
    }

    public static unsafe void KlDivBackwardDouble(double[] target, double[] grad, int len, double scale)
    {
        if (len <= 0) return;
        if (len < ParallelElementThreshold)
        {
            fixed (double* t = target, g = grad)
                ScaleDoubleChunk(t, g, 0, len, scale);
            return;
        }

        int parts = GetPartitionCount(len);
        int partSize = (len + parts - 1) / parts;
        Parallel.For(0, parts, part =>
        {
            int start = part * partSize;
            int end = Math.Min(start + partSize, len);
            if (start >= end) return;
            fixed (double* t = target, g = grad)
                ScaleDoubleChunk(t, g, start, end, scale);
        });
    }

    private static unsafe void ScaleDoubleChunk(double* src, double* dst, int start, int end, double scale)
    {
        int i = start;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            var vScale = Vector256.Create(scale);
            int limit4 = end - 3;
            for (; i < limit4; i += 4)
                Avx.Store(dst + i, Avx.Multiply(Avx.LoadVector256(src + i), vScale));
        }
#endif
        for (; i < end; i++)
            dst[i] = src[i] * scale;
    }

#if NET5_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double HorizontalSum(Vector256<float> v)
    {
        var lo = v.GetLower();
        var hi = v.GetUpper();
        var s = Sse.Add(lo, hi);
        s = Sse3.IsSupported ? Sse3.HorizontalAdd(s, s) : Sse.Add(s, Sse.Shuffle(s, s, 0b_01_00_11_10));
        s = Sse3.IsSupported ? Sse3.HorizontalAdd(s, s) : Sse.Add(s, Sse.Shuffle(s, s, 0b_00_01_00_01));
        return s.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double HorizontalSum(Vector256<double> v)
    {
        var lo = v.GetLower();
        var hi = v.GetUpper();
        var s = Sse2.Add(lo, hi);
        s = Sse2.Add(s, Sse2.UnpackHigh(s, s));
        return s.ToScalar();
    }
#endif
}
