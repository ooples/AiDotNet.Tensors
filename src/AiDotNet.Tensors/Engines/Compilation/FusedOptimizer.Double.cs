using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
using AiDotNet.Tensors.Engines.Simd;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Compilation;

// The double overloads of the per-parameter update kernels. Each one mirrors its float overload in FusedOptimizer.cs
// step for step, so a change to one belongs in both.
internal static partial class FusedOptimizer
{
    /// <summary>Double version of the float <c>SgdMomentumUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void SgdMomentumUpdateSimd(
        double* param, double* grad, double* velocity, int length,
        double lr, double momentum, bool nesterov)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vMu = Vector256.Create(momentum);
            var vLr = Vector256.Create(-lr);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var v = Fma.MultiplyAdd(vMu, Avx.LoadVector256(velocity + i), Avx.LoadVector256(grad + i));
                Avx.Store(velocity + i, v);
                if (nesterov)
                    v = Avx.Add(Avx.LoadVector256(grad + i), Avx.Multiply(vMu, v));
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, v, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            velocity[i] = momentum * velocity[i] + grad[i];
            double update = nesterov ? grad[i] + momentum * velocity[i] : velocity[i];
            param[i] -= lr * update;
        }
    }

    /// <summary>Double version of the float <c>SgdMomentumLearningRateVelocityUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void SgdMomentumLearningRateVelocityUpdateSimd(
        double* param, double* grad, double* velocity, int length, double lr, double momentum)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vMu = Vector256.Create(momentum);
            var vLr = Vector256.Create(lr);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var v = Fma.MultiplyAdd(vMu, Avx.LoadVector256(velocity + i), Avx.Multiply(vLr, Avx.LoadVector256(grad + i)));
                Avx.Store(velocity + i, v);
                Avx.Store(param + i, Avx.Subtract(Avx.LoadVector256(param + i), v));
            }
        }
#endif
        for (; i < length; i++)
        {
            velocity[i] = momentum * velocity[i] + lr * grad[i];
            param[i] -= velocity[i];
        }
    }

    /// <summary>Double version of the float <c>AdagradUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdagradUpdateSimd(
        double* param, double* grad, double* accumSq, int length, double lr, double eps)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vLr = Vector256.Create(-lr);
            var vEps = Vector256.Create(eps);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var acc = Fma.MultiplyAdd(g, g, Avx.LoadVector256(accumSq + i));
                Avx.Store(accumSq + i, acc);
                var update = Avx.Divide(g, Avx.Add(Avx.Sqrt(acc), vEps));
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            accumSq[i] += grad[i] * grad[i];
            param[i] -= lr * grad[i] / (System.Math.Sqrt(accumSq[i]) + eps);
        }
    }

    /// <summary>Double version of the float <c>RMSpropUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void RMSpropUpdateSimd(
        double* param, double* grad, double* v, int length,
        double lr, double rho, double eps)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vRho = Vector256.Create(rho);
            var v1mRho = Vector256.Create(1.0 - rho);
            var vLr = Vector256.Create(-lr);
            var vEps = Vector256.Create(eps);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var vNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(v + i), Avx.Multiply(v1mRho, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var update = Avx.Divide(g, Avx.Add(Avx.Sqrt(vNew), vEps));
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            v[i] = rho * v[i] + (1.0 - rho) * grad[i] * grad[i];
            param[i] -= lr * grad[i] / (System.Math.Sqrt(v[i]) + eps);
        }
    }

    /// <summary>Double version of the generalized <c>RMSpropUpdateSimd</c> (TF 1 / PyTorch momentum RMSprop).</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void RMSpropUpdateSimd(
        double* param, double* grad, double* v, double* m, int length,
        double lr, double rho, double eps, double momentum,
        bool epsilonInsideRoot, bool velocityIncludesLearningRate)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vRho = Vector256.Create(rho);
            var v1mRho = Vector256.Create(1.0 - rho);
            var vLr = Vector256.Create(lr);
            var vNegLr = Vector256.Create(-lr);
            var vEps = Vector256.Create(eps);
            var vMom = Vector256.Create(momentum);
            int simdLen = length & ~3;
            if (momentum == 0.0)
            {
                for (; i < simdLen; i += 4)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var vNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(v + i), Avx.Multiply(Avx.Multiply(v1mRho, g), g));
                    Avx.Store(v + i, vNew);
                    var denom = epsilonInsideRoot ? Avx.Sqrt(Avx.Add(vNew, vEps)) : Avx.Add(Avx.Sqrt(vNew), vEps);
                    var update = Avx.Divide(g, denom);
                    Avx.Store(param + i, Fma.MultiplyAdd(vNegLr, update, Avx.LoadVector256(param + i)));
                }
            }
            else if (velocityIncludesLearningRate)
            {
                for (; i < simdLen; i += 4)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var vNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(v + i), Avx.Multiply(Avx.Multiply(v1mRho, g), g));
                    Avx.Store(v + i, vNew);
                    var denom = epsilonInsideRoot ? Avx.Sqrt(Avx.Add(vNew, vEps)) : Avx.Add(Avx.Sqrt(vNew), vEps);
                    var step = Avx.Divide(Avx.Multiply(vLr, g), denom);
                    var mNew = Fma.MultiplyAdd(vMom, Avx.LoadVector256(m + i), step);
                    Avx.Store(m + i, mNew);
                    Avx.Store(param + i, Avx.Subtract(Avx.LoadVector256(param + i), mNew));
                }
            }
            else
            {
                for (; i < simdLen; i += 4)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var vNew = Fma.MultiplyAdd(vRho, Avx.LoadVector256(v + i), Avx.Multiply(Avx.Multiply(v1mRho, g), g));
                    Avx.Store(v + i, vNew);
                    var denom = epsilonInsideRoot ? Avx.Sqrt(Avx.Add(vNew, vEps)) : Avx.Add(Avx.Sqrt(vNew), vEps);
                    var mNew = Fma.MultiplyAdd(vMom, Avx.LoadVector256(m + i), Avx.Divide(g, denom));
                    Avx.Store(m + i, mNew);
                    Avx.Store(param + i, Fma.MultiplyAdd(vNegLr, mNew, Avx.LoadVector256(param + i)));
                }
            }
        }
#endif
        if (momentum == 0.0)
        {
            for (; i < length; i++)
            {
                v[i] = rho * v[i] + (1.0 - rho) * grad[i] * grad[i];
                double denom = epsilonInsideRoot ? System.Math.Sqrt(v[i] + eps) : (System.Math.Sqrt(v[i]) + eps);
                param[i] -= lr * grad[i] / denom;
            }
        }
        else if (velocityIncludesLearningRate)
        {
            for (; i < length; i++)
            {
                v[i] = rho * v[i] + (1.0 - rho) * grad[i] * grad[i];
                double denom = epsilonInsideRoot ? System.Math.Sqrt(v[i] + eps) : (System.Math.Sqrt(v[i]) + eps);
                m[i] = momentum * m[i] + (lr * grad[i]) / denom;
                param[i] -= m[i];
            }
        }
        else
        {
            for (; i < length; i++)
            {
                v[i] = rho * v[i] + (1.0 - rho) * grad[i] * grad[i];
                double denom = epsilonInsideRoot ? System.Math.Sqrt(v[i] + eps) : (System.Math.Sqrt(v[i]) + eps);
                m[i] = momentum * m[i] + grad[i] / denom;
                param[i] -= lr * m[i];
            }
        }
    }

    /// <summary>Double version of the float <c>LionUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void LionUpdateSimd(
        double* param, double* grad, double* m, int length,
        double lr, double beta1, double beta2, double weightDecay)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && Fma.IsSupported && length >= 4)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1.0 - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1.0 - beta2);
            var vLr = Vector256.Create(lr);
            var vWd = Vector256.Create(weightDecay);
            var zero = Vector256<double>.Zero;
            var one = Vector256.Create(1.0);
            var negOne = Vector256.Create(-1.0);
            int simdLen = length & ~3;

            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var mOld = Avx.LoadVector256(m + i);
                var c = Fma.MultiplyAdd(vB1, mOld, Avx.Multiply(v1mB1, g));
                var signPos = Avx.Compare(c, zero, FloatComparisonMode.OrderedGreaterThanSignaling);
                var signNeg = Avx.Compare(c, zero, FloatComparisonMode.OrderedLessThanSignaling);
                var signC = Avx.BlendVariable(zero, one, signPos);
                signC = Avx.BlendVariable(signC, negOne, signNeg);
                var p = Avx.LoadVector256(param + i);
                var update = Avx.Add(signC, Avx.Multiply(vWd, p));
                Avx.Store(param + i, Fma.MultiplyAddNegated(vLr, update, p));
                Avx.Store(m + i, Fma.MultiplyAdd(vB2, mOld, Avx.Multiply(v1mB2, g)));
            }
        }
#endif
        for (; i < length; i++)
        {
            double c = beta1 * m[i] + (1.0 - beta1) * grad[i];
            double signC = c > 0.0 ? 1.0 : (c < 0.0 ? -1.0 : 0.0);
            param[i] -= lr * (signC + weightDecay * param[i]);
            m[i] = beta2 * m[i] + (1.0 - beta2) * grad[i];
        }
    }

    /// <summary>Double version of the float <c>AdaMaxUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdaMaxUpdateSimd(
        double* param, double* grad, double* m, double* u, int length,
        double lr, double beta1, double beta2, double eps, int step)
    {
        double bc1 = 1.0 - System.Math.Pow(beta1, step);
        double lrAdj = lr / bc1;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1.0 - beta1);
            var vB2 = Vector256.Create(beta2);
            var vLr = Vector256.Create(-lrAdj);
            var vEps = Vector256.Create(eps);
            var signMask = Vector256.Create(0x7FFFFFFFFFFFFFFFUL).AsDouble(); // abs mask
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var absG = Avx.And(g, signMask);
                var uScaled = Avx.Multiply(vB2, Avx.LoadVector256(u + i));
                var uNew = Avx.Max(uScaled, absG);
                Avx.Store(u + i, uNew);
                var update = Avx.Divide(mNew, Avx.Add(uNew, vEps));
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, update, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            u[i] = System.Math.Max(beta2 * u[i], System.Math.Abs(grad[i]));
            double mHat = m[i] / bc1;
            param[i] -= lr * mHat / (u[i] + eps);
        }
    }

    /// <summary>Double version of the float <c>NadamUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void NadamUpdateSimd(
        double* param, double* grad, double* m, double* v, int length,
        double lr, double beta1, double beta2, double eps, int step)
    {
        double bc1 = 1.0 - System.Math.Pow(beta1, step);
        double bc2 = 1.0 - System.Math.Pow(beta2, step);
        double bc1Next = 1.0 - System.Math.Pow(beta1, step + 1);
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1.0 - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1.0 - beta2);
            var vLr = Vector256.Create(-lr);
            var vEps = Vector256.Create(eps);
            var vBc1Inv = Vector256.Create(1.0 / bc1);
            var vBc2Inv = Vector256.Create(1.0 / bc2);
            var vBc1NextInv = Vector256.Create(1.0 / bc1Next);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                Avx.Store(m + i, mNew);
                var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                Avx.Store(v + i, vNew);
                var vHat = Avx.Multiply(vNew, vBc2Inv);
                var mNesterovMom = Avx.Multiply(mNew, vBc1NextInv);
                var mNesterov = Avx.Add(Avx.Multiply(vB1, mNesterovMom), Avx.Multiply(Avx.Multiply(v1mB1, g), vBc1Inv));
                var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, Avx.Divide(mNesterov, denom), Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            double vHat = v[i] / bc2;
            double mNesterov = beta1 * (m[i] / bc1Next) + (1.0 - beta1) * grad[i] / bc1;
            param[i] -= lr * mNesterov / (System.Math.Sqrt(vHat) + eps);
        }
    }

    /// <summary>Double version of the float <c>AdaDeltaUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdaDeltaUpdateSimd(
        double* param, double* grad, double* accumGrad, double* accumUpdate, int length,
        double lr, double rho, double eps)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vRho = Vector256.Create(rho);
            var v1mRho = Vector256.Create(1.0 - rho);
            var vEps = Vector256.Create(eps);
            var vLr = Vector256.Create(lr);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var ag = Fma.MultiplyAdd(vRho, Avx.LoadVector256(accumGrad + i), Avx.Multiply(v1mRho, Avx.Multiply(g, g)));
                Avx.Store(accumGrad + i, ag);
                var rmsGrad = Avx.Sqrt(Avx.Add(ag, vEps));
                var rmsUpd = Avx.Sqrt(Avx.Add(Avx.LoadVector256(accumUpdate + i), vEps));
                var deltaX = Avx.Subtract(Vector256<double>.Zero, Avx.Multiply(Avx.Divide(rmsUpd, rmsGrad), g));
                var au = Fma.MultiplyAdd(vRho, Avx.LoadVector256(accumUpdate + i), Avx.Multiply(v1mRho, Avx.Multiply(deltaX, deltaX)));
                Avx.Store(accumUpdate + i, au);
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, deltaX, Avx.LoadVector256(param + i)));
            }
        }
#endif
        for (; i < length; i++)
        {
            accumGrad[i] = rho * accumGrad[i] + (1.0 - rho) * grad[i] * grad[i];
            double rmsGrad = System.Math.Sqrt(accumGrad[i] + eps);
            double rmsUpdate = System.Math.Sqrt(accumUpdate[i] + eps);
            double deltaX = -(rmsUpdate / rmsGrad) * grad[i];
            accumUpdate[i] = rho * accumUpdate[i] + (1.0 - rho) * deltaX * deltaX;
            param[i] += lr * deltaX;
        }
    }

    /// <summary>Double version of the float <c>LARSUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void LARSUpdateSimd(
        double* param, double* grad, double* velocity, int length,
        double lr, double momentum, double weightDecay, double trustCoeff, double eps)
    {
        double paramNorm = 0.0, gradNorm = 0.0;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var pAcc = Vector256<double>.Zero;
            var gAcc = Vector256<double>.Zero;
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var p = Avx.LoadVector256(param + i);
                var g = Avx.LoadVector256(grad + i);
                pAcc = Fma.MultiplyAdd(p, p, pAcc);
                gAcc = Fma.MultiplyAdd(g, g, gAcc);
            }
            paramNorm = SumOf(pAcc);
            gradNorm = SumOf(gAcc);
        }
#endif
        for (; i < length; i++)
        {
            paramNorm += param[i] * param[i];
            gradNorm += grad[i] * grad[i];
        }
        paramNorm = System.Math.Sqrt(paramNorm);
        gradNorm = System.Math.Sqrt(gradNorm);

        double localLr = lr;
        if (paramNorm >= eps && gradNorm >= eps && paramNorm > 0.0 && gradNorm > 0.0)
            localLr = lr * trustCoeff * paramNorm / (gradNorm + weightDecay * paramNorm + eps);

        i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vMomentum = Vector256.Create(momentum);
            var vLocalLr = Vector256.Create(localLr);
            var vWd = Vector256.Create(weightDecay);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var p = Avx.LoadVector256(param + i);
                var g = Fma.MultiplyAdd(vWd, p, Avx.LoadVector256(grad + i));
                var v = Fma.MultiplyAdd(vMomentum, Avx.LoadVector256(velocity + i), Avx.Multiply(vLocalLr, g));
                Avx.Store(velocity + i, v);
                Avx.Store(param + i, Avx.Subtract(p, v));
            }
        }
#endif
        for (; i < length; i++)
        {
            double g = grad[i] + weightDecay * param[i];
            velocity[i] = momentum * velocity[i] + localLr * g;
            param[i] -= velocity[i];
        }
    }

    /// <summary>Double version of the float <c>LAMBUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void LAMBUpdateSimd(
        double* param, double* grad, double* m, double* v, int length,
        double lr, double beta1, double beta2, double eps, double weightDecay, int step,
        double maxTrustRatio = 0.0, bool biasCorrection = true)
    {
        double bc1 = biasCorrection ? 1.0 - System.Math.Pow(beta1, step) : 1.0;
        double bc2 = biasCorrection ? 1.0 - System.Math.Pow(beta2, step) : 1.0;

        double paramNormSq = 0.0;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1.0 - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1.0 - beta2);
            var pNormAcc = Vector256<double>.Zero;
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var p = Avx.LoadVector256(param + i);
                Avx.Store(m + i, Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g)));
                Avx.Store(v + i, Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g))));
                pNormAcc = Fma.MultiplyAdd(p, p, pNormAcc);
            }
            paramNormSq = SumOf(pNormAcc);
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            paramNormSq += param[i] * param[i];
        }
        double paramNorm = System.Math.Sqrt(paramNormSq);

        double updateNormSq = 0.0;
        for (i = 0; i < length; i++)
        {
            double mHat = m[i] / bc1;
            double vHat = v[i] / bc2;
            double update = mHat / (System.Math.Sqrt(vHat) + eps) + weightDecay * param[i];
            updateNormSq += update * update;
        }
        double updateNorm = System.Math.Sqrt(updateNormSq);

        double trustRatio = (paramNorm > 0.0 && updateNorm > 0.0) ? paramNorm / updateNorm : 1.0;
        if (maxTrustRatio > 0.0 && trustRatio > maxTrustRatio) trustRatio = maxTrustRatio;
        double effectiveLr = lr * trustRatio;
        i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vLr = Vector256.Create(-effectiveLr);
            var vEps = Vector256.Create(eps);
            var vWd = Vector256.Create(weightDecay);
            var vBc1Inv = Vector256.Create(1.0 / bc1);
            var vBc2Inv = Vector256.Create(1.0 / bc2);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var mHat = Avx.Multiply(Avx.LoadVector256(m + i), vBc1Inv);
                var vHat = Avx.Multiply(Avx.LoadVector256(v + i), vBc2Inv);
                var adamUpdate = Avx.Divide(mHat, Avx.Add(Avx.Sqrt(vHat), vEps));
                var p = Avx.LoadVector256(param + i);
                var fullUpdate = Avx.Add(adamUpdate, Avx.Multiply(vWd, p));
                Avx.Store(param + i, Fma.MultiplyAdd(vLr, fullUpdate, p));
            }
        }
#endif
        for (; i < length; i++)
        {
            double mHat = m[i] / bc1;
            double vHat = v[i] / bc2;
            double update = mHat / (System.Math.Sqrt(vHat) + eps) + weightDecay * param[i];
            param[i] -= effectiveLr * update;
        }
    }

    /// <summary>Double version of the float <c>RAdamUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void RAdamUpdateSimd(
        double* param, double* grad, double* m, double* v, int length,
        double lr, double beta1, double beta2, double eps, int step)
    {
        double bc1d = 1.0 - System.Math.Pow(beta1, step);
        double bc2d = 1.0 - System.Math.Pow(beta2, step);
        double rhoInfd = 2.0 / (1.0 - beta2) - 1.0;
        double rhoTd = rhoInfd - 2.0 * step * System.Math.Pow(beta2, step) / bc2d;
        bool rectified = rhoTd > 4.0;
        double bc1 = bc1d;
        double bc2 = bc2d;
        double rt = rectified
            ? System.Math.Sqrt(((rhoTd - 4.0) * (rhoTd - 2.0) * rhoInfd) /
                               ((rhoInfd - 4.0) * (rhoInfd - 2.0) * rhoTd))
            : 0.0;

        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vB1 = Vector256.Create(beta1);
            var v1mB1 = Vector256.Create(1.0 - beta1);
            var vB2 = Vector256.Create(beta2);
            var v1mB2 = Vector256.Create(1.0 - beta2);
            var vBc1Inv = Vector256.Create(1.0 / bc1);
            int simdLen = length & ~3;

            if (rectified)
            {
                var vBc2Inv = Vector256.Create(1.0 / bc2);
                var vEps = Vector256.Create(eps);
                var vLr = Vector256.Create(-lr * rt);
                for (; i < simdLen; i += 4)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                    Avx.Store(m + i, mNew);
                    var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                    Avx.Store(v + i, vNew);
                    var mHat = Avx.Multiply(mNew, vBc1Inv);
                    var vHat = Avx.Multiply(vNew, vBc2Inv);
                    var denom = Avx.Add(Avx.Sqrt(vHat), vEps);
                    Avx.Store(param + i, Fma.MultiplyAdd(vLr, Avx.Divide(mHat, denom), Avx.LoadVector256(param + i)));
                }
            }
            else
            {
                var vLr = Vector256.Create(-lr);
                for (; i < simdLen; i += 4)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var mNew = Fma.MultiplyAdd(vB1, Avx.LoadVector256(m + i), Avx.Multiply(v1mB1, g));
                    Avx.Store(m + i, mNew);
                    var vNew = Fma.MultiplyAdd(vB2, Avx.LoadVector256(v + i), Avx.Multiply(v1mB2, Avx.Multiply(g, g)));
                    Avx.Store(v + i, vNew);
                    var mHat = Avx.Multiply(mNew, vBc1Inv);
                    Avx.Store(param + i, Fma.MultiplyAdd(vLr, mHat, Avx.LoadVector256(param + i)));
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
            double mHat = m[i] / bc1;
            if (rectified)
            {
                double vHat = v[i] / bc2;
                param[i] -= lr * rt * mHat / (System.Math.Sqrt(vHat) + eps);
            }
            else
            {
                param[i] -= lr * mHat;
            }
        }
    }

    /// <summary>Double version of the float <c>ASGDUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void ASGDUpdateSimd(
        double* param, double* grad, double* ax, int length,
        double lr, double lambd, double alpha, double weightDecay, double mu)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vLr = Vector256.Create(-lr);
            var vWd = Vector256.Create(weightDecay);
            var vLambd = Vector256.Create(lr * lambd);
            var vMu = Vector256.Create(mu);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var p = Avx.LoadVector256(param + i);
                var g = Avx.LoadVector256(grad + i);
                if (weightDecay != 0.0)
                    g = Fma.MultiplyAdd(vWd, p, g);
                var decayed = Fma.MultiplyAddNegated(vLambd, p, p);
                var pNew = Fma.MultiplyAdd(vLr, g, decayed);
                Avx.Store(param + i, pNew);
                var axOld = Avx.LoadVector256(ax + i);
                var axNew = Fma.MultiplyAdd(vMu, Avx.Subtract(pNew, axOld), axOld);
                Avx.Store(ax + i, axNew);
            }
        }
#endif
        for (; i < length; i++)
        {
            double g = grad[i] + weightDecay * param[i];
            param[i] = param[i] * (1.0 - lr * lambd) - lr * g;
            ax[i] += mu * (param[i] - ax[i]);
        }
        _ = alpha; // alpha is consumed by external schedule when lr is computed
    }

    /// <summary>Double version of the float <c>ProximalL1UpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void ProximalL1UpdateSimd(
        double* param, double* grad, int length, double lr, double l1Strength)
    {
        double threshold = lr * l1Strength;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vNegLr = Vector256.Create(-lr);
            var vThreshold = Vector256.Create(threshold);
            var vZero = Vector256<double>.Zero;
            var vAbsMask = Vector256.Create(0x7FFFFFFFFFFFFFFFL).AsDouble();
            var vSignMask = Vector256.Create(unchecked((long)0x8000000000000000UL)).AsDouble();
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var z = Fma.MultiplyAdd(vNegLr, Avx.LoadVector256(grad + i), Avx.LoadVector256(param + i));
                var magnitude = Avx.And(z, vAbsMask);
                var sign = Avx.And(z, vSignMask);
                var shrunk = Avx.Max(Avx.Subtract(magnitude, vThreshold), vZero);
                Avx.Store(param + i, Avx.Or(shrunk, sign));
            }
        }
#endif
        for (; i < length; i++)
        {
            double z = param[i] - lr * grad[i];
            double magnitude = System.Math.Abs(z) - threshold;
            param[i] = magnitude <= 0.0 ? 0.0 : (z > 0.0 ? magnitude : -magnitude);
        }
    }

    /// <summary>Double version of the float <c>AdmmUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void AdmmUpdateSimd(
        double* param, double* grad, double* z, double* u, int length,
        double lr, double rho, double l1)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vNegLr = Vector256.Create(-lr);
            var vRho = Vector256.Create(rho);
            var vL1 = Vector256.Create(l1);
            var vZero = Vector256<double>.Zero;
            var vAbsMask = Vector256.Create(0x7FFFFFFFFFFFFFFFL).AsDouble();
            var vSignMask = Vector256.Create(unchecked((long)0x8000000000000000UL)).AsDouble();
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var x = Avx.LoadVector256(param + i);
                var zi = Avx.LoadVector256(z + i);
                var ui = Avx.LoadVector256(u + i);

                var coupling = Avx.Add(Avx.Subtract(x, zi), ui);
                var total = Fma.MultiplyAdd(vRho, coupling, Avx.LoadVector256(grad + i));
                x = Fma.MultiplyAdd(vNegLr, total, x);
                Avx.Store(param + i, x);

                var t = Avx.Add(x, ui);
                var magnitude = Avx.And(t, vAbsMask);
                var sign = Avx.And(t, vSignMask);
                var zNew = Avx.Or(Avx.Max(Avx.Subtract(magnitude, vL1), vZero), sign);
                Avx.Store(z + i, zNew);

                Avx.Store(u + i, Avx.Add(ui, Avx.Subtract(x, zNew)));
            }
        }
#endif
        for (; i < length; i++)
        {
            double coupling = (param[i] - z[i]) + u[i];
            param[i] -= lr * (grad[i] + rho * coupling);

            double t = param[i] + u[i];
            double magnitude = System.Math.Abs(t) - l1;
            z[i] = magnitude <= 0.0 ? 0.0 : (t > 0.0 ? magnitude : -magnitude);

            u[i] += param[i] - z[i];
        }
    }

    /// <summary>Double version of the float <c>RpropUpdate</c>: the same update, four values at a time.</summary>
    [MethodImpl(Hot)]
    internal static unsafe void RpropUpdate(
        double* param, double* grad, double* prevGrad, double* stepSize, int length,
        double etaPlus, double etaMinus, double stepMin, double stepMax)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && length >= 4)
        {
            var vZero = Vector256<double>.Zero;
            var vOne = Vector256.Create(1.0);
            var vNegOne = Vector256.Create(-1.0);
            var vEtaPlus = Vector256.Create(etaPlus);
            var vEtaMinus = Vector256.Create(etaMinus);
            var vStepMin = Vector256.Create(stepMin);
            var vStepMax = Vector256.Create(stepMax);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var gPrev = Avx.LoadVector256(prevGrad + i);
                var g = Avx.LoadVector256(grad + i);
                var step = Avx.LoadVector256(stepSize + i);
                var prod = Avx.Multiply(gPrev, g);

                var posMask = Avx.Compare(prod, vZero, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                var negMask = Avx.Compare(prod, vZero, FloatComparisonMode.OrderedLessThanNonSignaling);

                var stepInc = Avx.Min(Avx.Multiply(step, vEtaPlus), vStepMax);
                var stepDec = Avx.Max(Avx.Multiply(step, vEtaMinus), vStepMin);
                var newStep = Avx.BlendVariable(step, stepInc, posMask);
                newStep = Avx.BlendVariable(newStep, stepDec, negMask);
                Avx.Store(stepSize + i, newStep);

                var gPos = Avx.Compare(g, vZero, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                var gNeg = Avx.Compare(g, vZero, FloatComparisonMode.OrderedLessThanNonSignaling);
                var signG = Avx.BlendVariable(vZero, vOne, gPos);
                signG = Avx.BlendVariable(signG, vNegOne, gNeg);

                var p = Avx.LoadVector256(param + i);
                var pUpdated = Avx.Subtract(p, Avx.Multiply(signG, newStep));
                Avx.Store(param + i, Avx.BlendVariable(pUpdated, p, negMask));

                Avx.Store(prevGrad + i, Avx.BlendVariable(g, vZero, negMask));
            }
        }
#endif
        for (; i < length; i++)
        {
            double gPrev = prevGrad[i];
            double g = grad[i];
            double sgnChange = gPrev * g;
            double step = stepSize[i];
            if (sgnChange > 0.0)
            {
                step = System.Math.Min(step * etaPlus, stepMax);
                stepSize[i] = step;
                param[i] -= System.Math.Sign(g) * step;
                prevGrad[i] = g;
            }
            else if (sgnChange < 0.0)
            {
                step = System.Math.Max(step * etaMinus, stepMin);
                stepSize[i] = step;
                prevGrad[i] = 0.0;
            }
            else
            {
                param[i] -= System.Math.Sign(g) * step;
                prevGrad[i] = g;
            }
        }
    }

    /// <summary>Double version of the float <c>FTRLUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void FTRLUpdateSimd(
        double* param, double* grad, double* z, double* n, int length,
        double lr, double l1Reg, double l2Reg, double lrPower, double beta = 0.0)
    {
        // A paused external schedule must leave both accumulators intact. FTRL divides by lr.
        if (lr == 0.0) return;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vL1 = Vector256.Create(l1Reg);
            var vNegOne = Vector256.Create(-1.0);
            var vOne = Vector256.Create(1.0);
            var vZero = Vector256<double>.Zero;
            var absMask = Vector256.Create(0x7FFFFFFFFFFFFFFFUL).AsDouble();
            int simdLen = length & ~3;

            if (lrPower == -0.5)
            {
                var vInvLr = Vector256.Create(1.0 / lr);
                var vBeta = Vector256.Create(beta);
                var vL2 = Vector256.Create(l2Reg);
                for (; i < simdLen; i += 4)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var nOld = Avx.LoadVector256(n + i);
                    var nNew = Fma.MultiplyAdd(g, g, nOld);
                    Avx.Store(n + i, nNew);

                    var sqrtNew = Avx.Sqrt(nNew);
                    var sqrtOld = Avx.Sqrt(nOld);
                    var sigma = Avx.Multiply(Avx.Subtract(sqrtNew, sqrtOld), vInvLr);

                    var p = Avx.LoadVector256(param + i);
                    var zOld = Avx.LoadVector256(z + i);
                    var zNew = Avx.Add(zOld, Fma.MultiplyAddNegated(sigma, p, g));
                    Avx.Store(z + i, zNew);

                    var absZ = Avx.And(zNew, absMask);
                    var belowThreshold = Avx.Compare(absZ, vL1, FloatComparisonMode.OrderedLessThanOrEqualSignaling);

                    var posM = Avx.Compare(zNew, vZero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var negM = Avx.Compare(zNew, vZero, FloatComparisonMode.OrderedLessThanSignaling);
                    var signZ = Avx.BlendVariable(vZero, vOne, posM);
                    signZ = Avx.BlendVariable(signZ, vNegOne, negM);

                    var denom = Fma.MultiplyAdd(Avx.Add(vBeta, sqrtNew), vInvLr, vL2);
                    var numerator = Fma.MultiplyAddNegated(signZ, vL1, zNew);
                    var result = Avx.Subtract(vZero, Avx.Divide(numerator, denom));
                    result = Avx.BlendVariable(result, vZero, belowThreshold);
                    Avx.Store(param + i, result);
                }
            }
            else
            {
                var sigmaArr = stackalloc double[4];
                var nNewArr = stackalloc double[4];
                var nOldArr = stackalloc double[4];
                var denomArr = stackalloc double[4];
                double negPower = -lrPower;
                double invLr = 1.0 / lr;

                for (; i < simdLen; i += 4)
                {
                    var g = Avx.LoadVector256(grad + i);
                    var nOld = Avx.LoadVector256(n + i);
                    var nNew = Fma.MultiplyAdd(g, g, nOld);
                    Avx.Store(n + i, nNew);

                    Avx.Store(nNewArr, nNew);
                    Avx.Store(nOldArr, nOld);
                    for (int j = 0; j < 4; j++)
                    {
                        double powNew = System.Math.Pow(nNewArr[j], negPower);
                        double powOld = System.Math.Pow(nOldArr[j], negPower);
                        sigmaArr[j] = (powNew - powOld) * invLr;
                        denomArr[j] = (beta + powNew) * invLr + l2Reg;
                    }
                    var sigma = Avx.LoadVector256(sigmaArr);
                    var denom = Avx.LoadVector256(denomArr);

                    var p = Avx.LoadVector256(param + i);
                    var zOld = Avx.LoadVector256(z + i);
                    var zNew = Avx.Add(zOld, Fma.MultiplyAddNegated(sigma, p, g));
                    Avx.Store(z + i, zNew);

                    var absZ = Avx.And(zNew, absMask);
                    var belowThreshold = Avx.Compare(absZ, vL1, FloatComparisonMode.OrderedLessThanOrEqualSignaling);

                    var posM = Avx.Compare(zNew, vZero, FloatComparisonMode.OrderedGreaterThanSignaling);
                    var negM = Avx.Compare(zNew, vZero, FloatComparisonMode.OrderedLessThanSignaling);
                    var signZ = Avx.BlendVariable(vZero, vOne, posM);
                    signZ = Avx.BlendVariable(signZ, vNegOne, negM);

                    var numerator = Fma.MultiplyAddNegated(signZ, vL1, zNew);
                    var result = Avx.Subtract(vZero, Avx.Divide(numerator, denom));
                    result = Avx.BlendVariable(result, vZero, belowThreshold);
                    Avx.Store(param + i, result);
                }
            }
        }
#endif
        for (; i < length; i++)
        {
            double g = grad[i];
            double nOld = n[i];
            n[i] += g * g;
            double powNew = lrPower == -0.5 ? System.Math.Sqrt(n[i]) : System.Math.Pow(n[i], -lrPower);
            double powOld = lrPower == -0.5 ? System.Math.Sqrt(nOld) : System.Math.Pow(nOld, -lrPower);
            double sigma = (powNew - powOld) / lr;
            z[i] += g - sigma * param[i];

            if (System.Math.Abs(z[i]) <= l1Reg)
                param[i] = 0.0;
            else
            {
                double sign = z[i] > 0.0 ? 1.0 : -1.0;
                param[i] = -(z[i] - sign * l1Reg) / ((beta + powNew) / lr + l2Reg);
            }
        }
    }

#if NET5_0_OR_GREATER
    [MethodImpl(HotInline)]
    private static double SumOf(Vector256<double> v)
    {
        var pair = Sse2.Add(v.GetLower(), v.GetUpper());
        return Sse2.AddScalar(pair, Sse2.UnpackHigh(pair, pair)).ToScalar();
    }
#endif

    /// <summary>Double version of the float <c>ScheduleFreeSgdUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe double ScheduleFreeSgdUpdateSimd(
        double* z, double* x, double* grad, int length,
        double lr, double weightSum)
    {
        double w_t = lr * lr;
        double c_t = w_t > 0.0 ? w_t / (weightSum + w_t) : 0.0; // rate 0 has no weight, also at sum 0
        double oneMinusC = 1.0 - c_t;

        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vLr = Vector256.Create(-lr);
            var vC = Vector256.Create(c_t);
            var vOneMinusC = Vector256.Create(oneMinusC);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var g = Avx.LoadVector256(grad + i);
                var zNew = Fma.MultiplyAdd(vLr, g, Avx.LoadVector256(z + i));
                Avx.Store(z + i, zNew);
                var xNew = Fma.MultiplyAdd(vOneMinusC, Avx.LoadVector256(x + i), Avx.Multiply(vC, zNew));
                Avx.Store(x + i, xNew);
            }
        }
#endif
        for (; i < length; i++)
        {
            z[i] -= lr * grad[i];
            x[i] = oneMinusC * x[i] + c_t * z[i];
        }
        return weightSum + w_t;
    }

    /// <summary>Double version of the float <c>ScheduleFreeYUpdateSimd</c>: the same update, four values at a time.</summary>
    [MethodImpl(HotInline)]
    internal static unsafe void ScheduleFreeYUpdateSimd(
        double* y, double* z, double* x, int length, double beta)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && length >= 4)
        {
            var vBeta = Vector256.Create(beta);
            var vOneMinusBeta = Vector256.Create(1.0 - beta);
            int simdLen = length & ~3;
            for (; i < simdLen; i += 4)
            {
                var zV = Avx.LoadVector256(z + i);
                var xV = Avx.LoadVector256(x + i);
                Avx.Store(y + i, Fma.MultiplyAdd(vBeta, xV, Avx.Multiply(vOneMinusBeta, zV)));
            }
        }
#endif
        for (; i < length; i++)
            y[i] = (1.0 - beta) * z[i] + beta * x[i];
    }
}
