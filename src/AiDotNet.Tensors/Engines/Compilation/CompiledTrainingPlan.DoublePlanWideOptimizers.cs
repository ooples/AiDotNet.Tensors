using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

internal sealed partial class CompiledTrainingPlan<T>
{
    /// <summary>
    /// Allocates the plan-wide state of a double plan's coupled optimizer, or returns null for an optimizer that keeps
    /// only per-parameter buffers. For Schedule-Free SGD it also seeds z (<paramref name="m"/>) and x
    /// (<paramref name="v"/>) from the weights and installs the hook that writes y before each forward.
    /// </summary>
    private unsafe FusedDoublePlanState? CreateDoublePlanState(
        OptimizerType optimizerType, FusedOptimizerExtras extras,
        double[][] weights, int[] weightOffset, bool[] stagedWeights, int[] lengths, double[][] m, double[][] v)
    {
        if (!RequiresFixedActiveDomain(optimizerType)) return null;
        var state = new FusedDoublePlanState { DAdaptationEstimate = extras.D0 };
        if (optimizerType == OptimizerType.LBFGS)
        {
            int total = 0;
            foreach (int length in lengths) total = checked(total + length);
            state.AllocateHistory(Math.Max(1, extras.LbfgsMemorySize), total);
        }
        if (optimizerType == OptimizerType.ScheduleFreeSGD)
        {
            for (int p = 0; p < lengths.Length; p++)
            {
                if (weights[p].Length == 0) continue;
                Array.Copy(weights[p], weightOffset[p], m[p], 0, lengths[p]);
                Array.Copy(weights[p], weightOffset[p], v[p], 0, lengths[p]);
            }
            double beta = extras.SfBeta;
            _preForwardParamTransform = () =>
            {
                RefreshOptimizerStaging(_parameters, (T[][])(object)weights, stagedWeights);
                for (int p = 0; p < lengths.Length; p++)
                {
                    if (!IsOptimizerParameterActive(p) || weights[p].Length == 0) continue;
                    fixed (double* pY = &weights[p][weightOffset[p]], pZ = m[p], pX = v[p])
                        FusedOptimizer.ScheduleFreeYUpdateSimd(pY, pZ, pX, lengths[p], beta);
                    MarkHostWeightMutated(p);
                }
                CommitOptimizerStaging(_parameters, (T[][])(object)weights, stagedWeights);
            };
        }
        return state;
    }

    /// <summary>
    /// The double form of the updates that couple every parameter through a reduction; each branch mirrors the float
    /// branch of the same name in ConfigureOptimizerFloat.
    /// </summary>
    /// <returns>Whether <paramref name="optType"/> is such an update, and so has been applied.</returns>
    private unsafe bool TryApplyDoublePlanWideUpdate(
        OptimizerType optType, FusedDoublePlanState state, FusedOptimizerExtras extras, double lr,
        double[][] weights, int[] weightOffset, double[][] grads, int[] gradOffset, int[] lengths,
        double[][] m, double[][] v)
    {
        var activeIndices = Enumerable.Range(0, lengths.Length).Where(IsOptimizerParameterActive).ToArray();
        if (activeIndices.Length == 0) return true;
        // The L-BFGS history covers every parameter; its reductions visit only the active ones.
        var activeRanges = new List<(int Start, int End)>();
        if (optType == OptimizerType.LBFGS)
        {
            int start = 0;
            for (int p = 0; p < lengths.Length; p++)
            {
                if (IsOptimizerParameterActive(p)) activeRanges.Add((start, start + lengths[p]));
                start += lengths[p];
            }
        }

        if (optType == OptimizerType.LBFGS)
        {
            // L-BFGS two-loop recursion (Nocedal 1980; Nocedal & Wright, Numerical Optimization,
            // Algorithm 7.4). This is NOT expressible as a per-element kernel: every one of the 2m+2
            // inner products couples all parameters, so the step runs as an alternating sequence of
            // global reductions and whole-vector axpys — the same two-phase shape HypergradientSGD and
            // DAdaptationSGD already use here, just repeated 2m times instead of once.
            //
            // Working entirely on the flat concatenation of all parameters keeps each of those a single
            // contiguous pass. Gather in, recurse, scatter out.
            double[] q = state.Q, prevX = state.PrevParam, prevG = state.PrevGrad;
            double[][] S = state.S, Y = state.Y;
            double[] rho = state.Rho, alpha = state.Alpha;
            int mem = S.Length;

            // Gather the flat gradient into q, and the flat parameters into the scratch we will need
            // for the curvature pair.
            int off = 0;
            for (int p = 0; p < lengths.Length; p++)
            {
                int len2 = lengths[p];
                if (!IsOptimizerParameterActive(p) || grads[p].Length == 0 || weights[p].Length == 0) { off += len2; continue; }
                fixed (double* pGrad = &grads[p][gradOffset[p]])
                    for (int i = 0; i < len2; i++) q[off + i] = pGrad[i];
                off += len2;
            }

            // Record the curvature pair (s, y) from the PREVIOUS step, now that we have x_k and g_k.
            // s_{k-1} = x_k - x_{k-1}, y_{k-1} = g_k - g_{k-1}.
            if (state.HasPrev)
            {
                int o2 = 0;
                double sy = 0, yy = 0;
                for (int p = 0; p < lengths.Length; p++)
                {
                    int len2 = lengths[p];
                    if (!IsOptimizerParameterActive(p) || weights[p].Length == 0) { o2 += len2; continue; }
                    fixed (double* pParam = &weights[p][weightOffset[p]])
                        for (int i = 0; i < len2; i++)
                        {
                            double sv = pParam[i] - prevX[o2 + i];
                            double yv = q[o2 + i] - prevG[o2 + i];
                            sy += sv * yv;
                            yy += yv * yv;
                        }
                    o2 += len2;
                }

                // Curvature condition. Accepting a pair with s.y <= 0 would make the implicit inverse
                // Hessian indefinite and the resulting direction can point uphill — the standard guard,
                // and the reason L-BFGS stays stable on non-convex objectives. Only an accepted pair is
                // written: once the ring is full, its slot still holds the oldest pair in use.
                if (sy > 1e-10)
                {
                    var sSlot = S[state.Head];
                    var ySlot = Y[state.Head];
                    o2 = 0;
                    for (int p = 0; p < lengths.Length; p++)
                    {
                        int len2 = lengths[p];
                        if (!IsOptimizerParameterActive(p) || weights[p].Length == 0) { o2 += len2; continue; }
                        fixed (double* pParam = &weights[p][weightOffset[p]])
                            for (int i = 0; i < len2; i++)
                            {
                                sSlot[o2 + i] = pParam[i] - prevX[o2 + i];
                                ySlot[o2 + i] = q[o2 + i] - prevG[o2 + i];
                            }
                        o2 += len2;
                    }

                    rho[state.Head] = (1.0 / sy);
                    state.Head = (state.Head + 1) % mem;
                    if (state.Count < mem) state.Count++;
                    state.GammaNum = sy;
                    state.GammaDen = yy;
                }
            }

            // Save x_k, g_k for the next step's pair before the update overwrites x.
            {
                int o3 = 0;
                for (int p = 0; p < lengths.Length; p++)
                {
                    int len2 = lengths[p];
                    if (!IsOptimizerParameterActive(p) || weights[p].Length == 0) { o3 += len2; continue; }
                    fixed (double* pParam = &weights[p][weightOffset[p]])
                        for (int i = 0; i < len2; i++) prevX[o3 + i] = pParam[i];
                    o3 += len2;
                }
                foreach (var range in activeRanges) Array.Copy(q, range.Start, prevG, range.Start, range.End - range.Start);
                state.HasPrev = true;
            }

            // Backward loop: newest pair first. alpha_i = rho_i * (s_i . q); q -= alpha_i * y_i.
            int count = state.Count;
            for (int j = 0; j < count; j++)
            {
                int slot = ((state.Head - 1 - j) % mem + mem) % mem;
                var sS = S[slot];
                var yS = Y[slot];
                double dot = 0;
                foreach (var range in activeRanges)
                    for (int i = range.Start; i < range.End; i++) dot += sS[i] * q[i];
                double a = rho[slot] * dot;
                alpha[slot] = a;
                foreach (var range in activeRanges)
                    for (int i = range.Start; i < range.End; i++) q[i] -= a * yS[i];
            }

            // Initial inverse-Hessian scaling gamma = (s.y)/(y.y) from the newest pair. Without it the
            // first iterations take a raw gradient-sized step and L-BFGS loses most of its advantage.
            double gamma = (count > 0 && state.GammaDen > 0.0) ? state.GammaNum / state.GammaDen : 1.0;
            foreach (var range in activeRanges)
                for (int i = range.Start; i < range.End; i++) q[i] *= gamma;

            // Forward loop: oldest pair first. beta = rho_i * (y_i . r); r += s_i * (alpha_i - beta).
            for (int j = count - 1; j >= 0; j--)
            {
                int slot = ((state.Head - 1 - j) % mem + mem) % mem;
                var sS = S[slot];
                var yS = Y[slot];
                double dot = 0;
                foreach (var range in activeRanges)
                    for (int i = range.Start; i < range.End; i++) dot += yS[i] * q[i];
                double b = rho[slot] * dot;
                double diff = alpha[slot] - b;
                foreach (var range in activeRanges)
                    for (int i = range.Start; i < range.End; i++) q[i] += diff * sS[i];
            }

            // q now holds H*g, the quasi-Newton direction (before negation). No line search here: the
            // tape yields one gradient per step and re-evaluating the loss at trial points would mean
            // extra forward passes the caller did not ask for, so the schedule's lr is the step length.
            // gamma already scales the direction sensibly, which is why lr = 1 is a reasonable default.
            int o4 = 0;
            for (int p = 0; p < lengths.Length; p++)
            {
                int len2 = lengths[p];
                if (!IsOptimizerParameterActive(p) || weights[p].Length == 0) { o4 += len2; continue; }
                fixed (double* pParam = &weights[p][weightOffset[p]])
                    for (int i = 0; i < len2; i++) pParam[i] -= lr * q[o4 + i];
                o4 += len2;
                MarkHostWeightMutated(p);
            }
            return true;
        }
        if (optType == OptimizerType.TrustRegion)
        {
            // Trust-region Cauchy point with B = I (Nocedal & Wright, Algorithm 4.1 / eq. 4.11):
            //   alpha = min(radius / ||g||, lr);  x -= alpha * g
            // ||g|| couples every parameter, so this is a global reduction followed by an elementwise
            // step — exactly the shape HypergradientSGD uses, which is why it fits the plan despite not
            // being a per-element kernel.
            //
            // The radius is NOT adapted here. Classical trust region rescales it from the ratio of actual
            // to predicted reduction, and the actual reduction needs the loss at the trial point; a fused
            // step has one gradient and no loss evaluation. Callers adapt it between configurations,
            // which is where AiDotNet's TrustRegionOptimizer already does it (per epoch).
            double norm2 = 0;
            foreach (int p in activeIndices)
            {
                if (grads[p].Length == 0) continue;
                int len2 = lengths[p];
                fixed (double* pGrad = &grads[p][gradOffset[p]])
                    for (int i = 0; i < len2; i++) norm2 += pGrad[i] * pGrad[i];
            }
            double gradNorm = Math.Sqrt(norm2);

            // A vanishing gradient means there is no descent direction and radius/||g|| would blow up.
            // Take no step rather than an unbounded one.
            if (gradNorm > 1e-10)
            {
                double alphaTr = Math.Min(extras.TrustRegionRadius / gradNorm, lr);
                foreach (int p in activeIndices)
                {
                    if (grads[p].Length == 0 || weights[p].Length == 0) continue;
                    int len2 = lengths[p];
                    fixed (double* pParam = &weights[p][weightOffset[p]],
                           pGrad = &grads[p][gradOffset[p]])
                        for (int i = 0; i < len2; i++) pParam[i] -= alphaTr * pGrad[i];
                    MarkHostWeightMutated(p);
                }
            }
            return true;
        }
        if (optType == OptimizerType.ConjugateGradient)
        {
            // Fletcher-Reeves CG. Structurally SGD-with-momentum where the coefficient is recomputed
            // every step, which is precisely why it cannot reuse the SGDMomentum kernel: that one bakes
            // beta1 in at plan-build time. Two global reductions plus an elementwise update - the same
            // two-phase shape HypergradientSGD uses.
            //
            //   beta = (g.g) / (g_prev.g_prev)
            //   d    = -g + beta*d_prev            (d_prev lives in m[p])
            //   if d.g >= 0: d = -g                (Powell restart)
            //   x   += lr*d
            double gg = 0;
            foreach (int p in activeIndices)
            {
                if (grads[p].Length == 0) continue;
                int len2 = lengths[p];
                fixed (double* pGrad = &grads[p][gradOffset[p]])
                    for (int i = 0; i < len2; i++) gg += pGrad[i] * pGrad[i];
            }

            // First step, or a vanished previous gradient: fall back to steepest descent rather than
            // dividing by ~0 and poisoning every later direction with a non-finite beta.
            double beta = state.CgPrevGradNorm2 > 1e-30
                ? (gg / state.CgPrevGradNorm2)
                : 0.0;

            // Build d into m[p], then test whether it still descends.
            double dg = 0;
            foreach (int p in activeIndices)
            {
                if (grads[p].Length == 0) continue;
                int len2 = lengths[p];
                fixed (double* pGrad = &grads[p][gradOffset[p]], pD = m[p])
                    for (int i = 0; i < len2; i++)
                    {
                        double d = -pGrad[i] + beta * pD[i];
                        pD[i] = d;
                        dg += d * pGrad[i];
                    }
            }

            // Powell restart: a conjugate direction that stopped pointing downhill would be followed
            // uphill while the optimizer still reported progress. Rebuild as steepest descent.
            bool restart = dg >= 0;
            if (restart)
                foreach (int p in activeIndices)
                {
                    if (grads[p].Length == 0) continue;
                    int len2 = lengths[p];
                    fixed (double* pGrad = &grads[p][gradOffset[p]], pD = m[p])
                        for (int i = 0; i < len2; i++) pD[i] = -pGrad[i];
                }

            foreach (int p in activeIndices)
            {
                if (grads[p].Length == 0 || weights[p].Length == 0) continue;
                int len2 = lengths[p];
                fixed (double* pParam = &weights[p][weightOffset[p]], pD = m[p])
                    for (int i = 0; i < len2; i++) pParam[i] += lr * pD[i];
                MarkHostWeightMutated(p);
            }

            state.CgPrevGradNorm2 = gg;
            return true;
        }

        if (optType == OptimizerType.HypergradientSGD)
        {
            // Hypergradient descent (Baydin et al. 2018): the effective lr is the
            // per-step schedule base PLUS an adjustment accumulated from successive
            // gradient inner products: adj_t = adj_{t-1} + β·⟨g_t, g_{t-1}⟩, then
            // lr_eff = schedule.GetLr(t) + adj_t, and p -= lr_eff·g. prevGrad is in
            // m[p]. Threading the per-step `lr` in means a non-constant LrSchedule is
            // honored (was previously frozen at GetLr(1)); a constant schedule
            // reduces to plain hypergradient from that base.
            double inner = 0;
            foreach (int p in activeIndices)
            {
                if (grads[p].Length == 0) continue;
                int len2 = lengths[p];
                fixed (double* pGrad = &grads[p][gradOffset[p]], pPrev = m[p])
                    for (int i = 0; i < len2; i++) inner += pGrad[i] * pPrev[i];
            }
            state.HypergradientAdjustment += extras.HyperLr * inner;
            double newLr = lr + state.HypergradientAdjustment;
            foreach (int p in activeIndices)
            {
                // Skip params with no gradient OR no materialized weight backing (#1738).
                if (grads[p].Length == 0 || weights[p].Length == 0) continue;
                int len2 = lengths[p];
                fixed (double* pParam = &weights[p][weightOffset[p]],
                       pGrad = &grads[p][gradOffset[p]], pPrev = m[p])
                    for (int i = 0; i < len2; i++) { pParam[i] -= newLr * pGrad[i]; pPrev[i] = pGrad[i]; }
                MarkHostWeightMutated(p);
            }
            return true;
        }
        if (optType == OptimizerType.DAdaptationSGD)
        {
            // Defazio & Mishchenko 2023 (growth-bounded, Prodigy). s, ‖s‖², r are GLOBAL.
            double growth = extras.DGrowthRate;
            double gamma = state.DAdaptationEstimate * lr;
            double gNorm2 = 0, sNorm2 = 0;
            foreach (int p in activeIndices)
            {
                if (grads[p].Length == 0) continue;
                int len2 = lengths[p];
                fixed (double* pGrad = &grads[p][gradOffset[p]], pS = m[p])
                    for (int i = 0; i < len2; i++)
                    {
                        pS[i] += gamma * pGrad[i];
                        gNorm2 += pGrad[i] * pGrad[i];
                        sNorm2 += pS[i] * pS[i];
                    }
            }
            state.DAdaptationRAccum += gamma * gamma * gNorm2;
            double dHat = (sNorm2 / (Math.Sqrt(state.DAdaptationRAccum) + 1e-30));
            double dCapped = double.IsPositiveInfinity(growth) ? dHat : Math.Min(dHat, state.DAdaptationEstimate * growth);
            double dNew = Math.Max(state.DAdaptationEstimate, dCapped);
            double gammaNew = dNew * lr;
            foreach (int p in activeIndices)
            {
                // Skip params with no gradient OR no materialized weight backing (#1738).
                if (grads[p].Length == 0 || weights[p].Length == 0) continue;
                int len2 = lengths[p];
                fixed (double* pParam = &weights[p][weightOffset[p]],
                       pGrad = &grads[p][gradOffset[p]])
                    for (int i = 0; i < len2; i++) pParam[i] -= gammaNew * pGrad[i];
                MarkHostWeightMutated(p);
            }
            state.DAdaptationEstimate = dNew;
            return true;
        }
        if (optType == OptimizerType.ScheduleFreeSGD)
        {
            // The pre-forward hook already wrote y into the live backing and
            // the backward computed grad at y. Update z (SGD step) and x
            // (running weighted average) per parameter, then restore x into
            // the live backing so the user/eval sees the average weights.
            // weightSum is global (lr is shared across params each step), so
            // every per-param call consumes the SAME weightSum and returns
            // the SAME new value — capture it once.
            double wsNext = state.ScheduleFreeWeightSum;
            foreach (int p in activeIndices)
            {
                if (grads[p].Length == 0 || weights[p].Length == 0) continue;
                int len2 = lengths[p];
                fixed (double* pZ = m[p], pX = v[p],
                       pGrad = &grads[p][gradOffset[p]])
                    wsNext = FusedOptimizer.ScheduleFreeSgdUpdateSimd(
                        pZ, pX, pGrad, len2, lr, state.ScheduleFreeWeightSum);
                Array.Copy(v[p], 0, weights[p], weightOffset[p], len2); // live backing ← x (eval copy)
                MarkHostWeightMutated(p);
            }
            state.ScheduleFreeWeightSum = wsNext;
            return true;
        }
        return false;
    }
}
