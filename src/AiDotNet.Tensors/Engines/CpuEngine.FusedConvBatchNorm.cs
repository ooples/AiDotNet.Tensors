// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <inheritdoc/>
    public virtual Tensor<T> FusedConv2DBatchNorm<T>(
        Tensor<T> input, Tensor<T> kernel, Tensor<T>? bias,
        Tensor<T> gamma, Tensor<T> beta, Tensor<T> runningMean, Tensor<T> runningVariance, double epsilon,
        int strideH, int strideW, int padH, int padW, int dilationH, int dilationW,
        FusedActivationType activation)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (kernel is null) throw new ArgumentNullException(nameof(kernel));
        if (gamma is null) throw new ArgumentNullException(nameof(gamma));
        if (beta is null) throw new ArgumentNullException(nameof(beta));
        if (runningMean is null) throw new ArgumentNullException(nameof(runningMean));
        if (runningVariance is null) throw new ArgumentNullException(nameof(runningVariance));
        if (kernel.Rank != 4) throw new ArgumentException($"FusedConv2DBatchNorm requires a rank-4 kernel, got rank {kernel.Rank}.", nameof(kernel));
        int outChannels = kernel.Shape[0];
        if (gamma.Length != outChannels)
            throw new ArgumentException($"{nameof(gamma)} has {gamma.Length} elements; the kernel has {outChannels} output channels.", nameof(gamma));
        if (beta.Length != outChannels)
            throw new ArgumentException($"{nameof(beta)} has {beta.Length} elements; the kernel has {outChannels} output channels.", nameof(beta));
        if (runningMean.Length != outChannels)
            throw new ArgumentException($"{nameof(runningMean)} has {runningMean.Length} elements; the kernel has {outChannels} output channels.", nameof(runningMean));
        if (runningVariance.Length != outChannels)
            throw new ArgumentException($"{nameof(runningVariance)} has {runningVariance.Length} elements; the kernel has {outChannels} output channels.", nameof(runningVariance));
        if (bias is not null && bias.Length != outChannels)
            throw new ArgumentException($"bias has {bias.Length} elements; the kernel has {outChannels} output channels.", nameof(bias));

        // Recording (a tape or graph capture) keeps the unfused ops, which record their own nodes, so gradients and
        // captured plans are unchanged. Folding is for inference, where the statistics are frozen.
        if (GraphMode.IsActive || (GradientTape<T>.Current is not null && !NoGradScope<T>.IsSuppressed))
        {
            var conv = FusedConv2D(input, kernel, bias, strideH, strideW, padH, padW, dilationH, dilationW, FusedActivationType.None);
            // BatchNormAffine is the differentiable form of inference batch norm (gradients for x, gamma and beta, as
            // PyTorch gives in eval mode); BatchNormInference records nothing.
            // The activation as recorded ops: the handlers of most fused activations compute on the host and record
            // nothing, which left the inputs with no gradient for those activations.
            return ApplyActivationRecorded(BatchNormAffine(conv, gamma, beta, runningMean, runningVariance, epsilon), activation);
        }

        var (foldedKernel, foldedBias) = ConvBatchNormFold<T>.Get(kernel, bias, gamma, beta, runningMean, runningVariance, epsilon,
            ConvBatchNormFold<T>.FoldOnHost);
        return FusedConv2D(input, foldedKernel, foldedBias, strideH, strideW, padH, padW, dilationH, dilationW, activation);
    }

    /// <summary>
    /// Batch norm folded into the convolution before it, per output channel o with s = gamma[o] / sqrt(var[o] + eps):
    /// kernel'[o] = kernel[o] * s and bias'[o] = beta[o] + (bias[o] - mean[o]) * s. Cached by the kernel tensor and
    /// rebuilt when any of the six parameters changes version or identity, or epsilon changes, so inference folds once.
    /// The folded tensors keep one identity across calls, so device weight caches (and transforms derived from the
    /// weights, such as Winograd filters) keyed by it stay valid.
    /// </summary>
    internal static class ConvBatchNormFold<T>
    {
        private sealed class Entry
        {
            internal Tensor<T>? Bias, Gamma, Beta, Mean, Variance;
            internal int KernelVer, KernelGpuVer, BiasVer, BiasGpuVer;
            internal int GammaVer, GammaGpuVer, BetaVer, BetaGpuVer;
            internal int MeanVer, MeanGpuVer, VarianceVer, VarianceGpuVer;
            internal double Epsilon;
            internal Tensor<T> Kernel = new(new[] { 0 });
            internal Tensor<T> FoldedBias = new(new[] { 0 });

            internal bool MatchesVersions(Tensor<T> kernel, Tensor<T>? bias, Tensor<T> gamma, Tensor<T> beta,
                Tensor<T> mean, Tensor<T> variance)
                => KernelVer == kernel.Version && KernelGpuVer == kernel.GpuCacheVersion
                    && BiasVer == (bias?.Version ?? -1) && BiasGpuVer == (bias?.GpuCacheVersion ?? -1)
                    && GammaVer == gamma.Version && GammaGpuVer == gamma.GpuCacheVersion
                    && BetaVer == beta.Version && BetaGpuVer == beta.GpuCacheVersion
                    && MeanVer == mean.Version && MeanGpuVer == mean.GpuCacheVersion
                    && VarianceVer == variance.Version && VarianceGpuVer == variance.GpuCacheVersion;
        }

        private static readonly ConditionalWeakTable<Tensor<T>, Entry> s_entries = new();

        internal static (Tensor<T> Kernel, Tensor<T> Bias) Get(Tensor<T> kernel, Tensor<T>? bias, Tensor<T> gamma,
            Tensor<T> beta, Tensor<T> mean, Tensor<T> variance, double epsilon,
            Func<Tensor<T>, Tensor<T>?, Tensor<T>, Tensor<T>, Tensor<T>, Tensor<T>, double, (Tensor<T>, Tensor<T>)> fold,
            Action<Tensor<T>>? releaseReplaced = null)
        {
            lock (s_entries)
            {
                if (s_entries.TryGetValue(kernel, out var entry)
                    && ReferenceEquals(entry.Bias, bias) && ReferenceEquals(entry.Gamma, gamma)
                    && ReferenceEquals(entry.Beta, beta) && ReferenceEquals(entry.Mean, mean)
                    && ReferenceEquals(entry.Variance, variance) && entry.Epsilon.Equals(epsilon)
                    && entry.MatchesVersions(kernel, bias, gamma, beta, mean, variance))
                    return (entry.Kernel, entry.FoldedBias);

                // The folded tensors are a cache, not results of the caller's call: a TensorScope must not free them.
                (Tensor<T> foldedKernel, Tensor<T> foldedBias) folded;
                using (TensorScope.Suspend())
                    folded = fold(kernel, bias, gamma, beta, mean, variance, epsilon);
                var (foldedKernel, foldedBias) = folded;
                var created = new Entry
                {
                    Bias = bias, Gamma = gamma, Beta = beta, Mean = mean, Variance = variance,
                    KernelVer = kernel.Version, KernelGpuVer = kernel.GpuCacheVersion,
                    BiasVer = bias?.Version ?? -1, BiasGpuVer = bias?.GpuCacheVersion ?? -1,
                    GammaVer = gamma.Version, GammaGpuVer = gamma.GpuCacheVersion,
                    BetaVer = beta.Version, BetaGpuVer = beta.GpuCacheVersion,
                    MeanVer = mean.Version, MeanGpuVer = mean.GpuCacheVersion,
                    VarianceVer = variance.Version, VarianceGpuVer = variance.GpuCacheVersion,
                    Epsilon = epsilon, Kernel = foldedKernel, FoldedBias = foldedBias,
                };
                // A fold made while the weights are training is replaced at every evaluation; its folded tensors are
                // the cache's own, so the engine frees their device memory now rather than at their finalizers.
                if (entry is not null && releaseReplaced is not null)
                {
                    releaseReplaced(entry.Kernel);
                    releaseReplaced(entry.FoldedBias);
                }
                s_entries.Remove(kernel);
                s_entries.Add(kernel, created);
                return (foldedKernel, foldedBias);
            }
        }

        /// <summary>
        /// Forgets the fold cached for <paramref name="kernel"/>, handing its folded tensors to
        /// <paramref name="release"/>; nothing when there is none.
        /// </summary>
        internal static void Forget(Tensor<T> kernel, Action<Tensor<T>> release)
        {
            Entry? entry;
            lock (s_entries)
            {
                if (!s_entries.TryGetValue(kernel, out entry)) return;
                s_entries.Remove(kernel);
            }
            release(entry.Kernel);
            release(entry.FoldedBias);
        }

        internal static (Tensor<T> Kernel, Tensor<T> Bias) FoldOnHost(Tensor<T> kernel, Tensor<T>? bias, Tensor<T> gamma,
            Tensor<T> beta, Tensor<T> mean, Tensor<T> variance, double epsilon)
        {
            int outChannels = kernel.Shape[0];
            int perChannel = kernel.Length / outChannels;
            var foldedW = new T[kernel.Length];
            var foldedB = new T[outChannels];

            if (typeof(T) == typeof(float))
            {
                var wf = (float[])(object)foldedW;
                var bf = (float[])(object)foldedB;
                using var wLease = ((Tensor<float>)(object)kernel).Lease();
                using var gLease = ((Tensor<float>)(object)gamma).Lease();
                using var bLease = ((Tensor<float>)(object)beta).Lease();
                using var mLease = ((Tensor<float>)(object)mean).Lease();
                using var vLease = ((Tensor<float>)(object)variance).Lease();
                using var cLease = bias is null ? default : ((Tensor<float>)(object)bias).Lease();
                var wSrc = wLease.Span;
                var gSrc = gLease.Span;
                var bSrc = bLease.Span;
                var mSrc = mLease.Span;
                var vSrc = vLease.Span;
                var cSrc = bias is null ? ReadOnlySpan<float>.Empty : cLease.Span;
                for (int o = 0; o < outChannels; o++)
                {
                    double s = gSrc[o] / Math.Sqrt(vSrc[o] + epsilon);
                    double convBias = cSrc.IsEmpty ? 0.0 : cSrc[o];
                    bf[o] = (float)(bSrc[o] + (convBias - mSrc[o]) * s);
                    int start = o * perChannel;
                    int end = start + perChannel;
                    for (int i = start; i < end; i++)
                        wf[i] = (float)(wSrc[i] * s);
                }
                return (new Tensor<T>(foldedW, kernel.Shape.ToArray()), new Tensor<T>(foldedB, new[] { outChannels }));
            }

            if (typeof(T) == typeof(double))
            {
                var wd = (double[])(object)foldedW;
                var bd = (double[])(object)foldedB;
                using var wLease = ((Tensor<double>)(object)kernel).Lease();
                using var gLease = ((Tensor<double>)(object)gamma).Lease();
                using var bLease = ((Tensor<double>)(object)beta).Lease();
                using var mLease = ((Tensor<double>)(object)mean).Lease();
                using var vLease = ((Tensor<double>)(object)variance).Lease();
                using var cLease = bias is null ? default : ((Tensor<double>)(object)bias).Lease();
                var wSrc = wLease.Span;
                var gSrc = gLease.Span;
                var bSrc = bLease.Span;
                var mSrc = mLease.Span;
                var vSrc = vLease.Span;
                var cSrc = bias is null ? ReadOnlySpan<double>.Empty : cLease.Span;
                for (int o = 0; o < outChannels; o++)
                {
                    double s = gSrc[o] / Math.Sqrt(vSrc[o] + epsilon);
                    double convBias = cSrc.IsEmpty ? 0.0 : cSrc[o];
                    bd[o] = bSrc[o] + (convBias - mSrc[o]) * s;
                    int start = o * perChannel;
                    int end = start + perChannel;
                    for (int i = start; i < end; i++)
                        wd[i] = wSrc[i] * s;
                }
                return (new Tensor<T>(foldedW, kernel.Shape.ToArray()), new Tensor<T>(foldedB, new[] { outChannels }));
            }

            using var wGenLease = kernel.Lease();
            using var gGenLease = gamma.Lease();
            using var bGenLease = beta.Lease();
            using var mGenLease = mean.Lease();
            using var vGenLease = variance.Lease();
            using var cGenLease = bias is null ? default : bias.Lease();
            var wSpan = wGenLease.Span;
            var gSpan = gGenLease.Span;
            var bSpan = bGenLease.Span;
            var mSpan = mGenLease.Span;
            var vSpan = vGenLease.Span;
            var cSpan = bias is null ? ReadOnlySpan<T>.Empty : cGenLease.Span;
            var ops = MathHelper.GetNumericOperations<T>();
            for (int o = 0; o < outChannels; o++)
            {
                double s = ops.ToDouble(gSpan[o]) / Math.Sqrt(ops.ToDouble(vSpan[o]) + epsilon);
                double convBias = cSpan.IsEmpty ? 0.0 : ops.ToDouble(cSpan[o]);
                foldedB[o] = ops.FromDouble(ops.ToDouble(bSpan[o]) + (convBias - ops.ToDouble(mSpan[o])) * s);
                int start = o * perChannel;
                for (int i = start; i < start + perChannel; i++)
                    foldedW[i] = ops.FromDouble(ops.ToDouble(wSpan[i]) * s);
            }
            return (new Tensor<T>(foldedW, kernel.Shape.ToArray()), new Tensor<T>(foldedB, new[] { outChannels }));
        }
    }
}
