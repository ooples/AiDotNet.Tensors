// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
#endif
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

public sealed partial class KnowledgeDistillationFusedKernelTests
{
    private static readonly string[] ExpectedKernelEntryPoints =
    {
        "kd_reduce_loss_strided_f32",
        "kd_full_fwd_dense_f32",
        "kd_full_fwd_index_f32",
        "kd_full_bwd_dense_f32",
        "kd_full_bwd_index_f32",
        "kd_sparse_fwd_dense_f32",
        "kd_sparse_fwd_index_f32",
        "kd_sparse_bwd_dense_f32",
        "kd_sparse_bwd_index_f32",
        "kd_sparse_bwd_teacher_f32",
        "kd_temp_softmax_topk_f32",
        "kd_accumulate_components_f32",
    };

    // =========================================================================
    // 1. Exact Mathematical Reference Implementations (Hinton 2015 + Tail-Bucket)
    // =========================================================================

    private static (double Loss, double[] GradStudent, double[] GradTeacher, double[]? GradDenseTargets)
        ReferenceFullDistillation(
            double[] studentLogits,
            double[] teacherLogits,
            double[]? denseTargets,
            int[]? targetIndices,
            int rows,
            int cols,
            double temperature,
            double alpha)
    {
        bool hasLabels = alpha > 0.0 && (denseTargets is not null || targetIndices is not null);
        double effAlpha = hasLabels ? alpha : 0.0;
        double softWeight = hasLabels ? (1.0 - alpha) : 1.0;
        double invT = 1.0 / temperature;
        double tempSq = temperature * temperature;

        var gradS = new double[rows * cols];
        var gradT = new double[rows * cols];
        double[]? gradY = denseTargets is not null ? new double[rows * cols] : null;
        double totalLoss = 0.0;

        for (int r = 0; r < rows; r++)
        {
            int off = r * cols;
            double maxST = double.NegativeInfinity;
            double maxTT = double.NegativeInfinity;
            double maxS1 = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                maxST = Math.Max(maxST, studentLogits[off + c] * invT);
                maxTT = Math.Max(maxTT, teacherLogits[off + c] * invT);
                maxS1 = Math.Max(maxS1, studentLogits[off + c]);
            }

            double sumST = 0.0, sumTT = 0.0, sumS1 = 0.0;
            for (int c = 0; c < cols; c++)
            {
                sumST += Math.Exp(studentLogits[off + c] * invT - maxST);
                sumTT += Math.Exp(teacherLogits[off + c] * invT - maxTT);
                sumS1 += Math.Exp(studentLogits[off + c] - maxS1);
            }
            double lseST = maxST + Math.Log(sumST);
            double lseTT = maxTT + Math.Log(sumTT);
            double lseS1 = maxS1 + Math.Log(sumS1);

            double klRow = 0.0;
            double dotPSPT = 0.0;
            var uArr = new double[cols];
            var vArr = new double[cols];
            var pST = new double[cols];
            var pTT = new double[cols];
            for (int c = 0; c < cols; c++)
            {
                double u = teacherLogits[off + c] * invT - lseTT;
                double v = studentLogits[off + c] * invT - lseST;
                uArr[c] = u;
                vArr[c] = v;
                pTT[c] = Math.Exp(u);
                pST[c] = Math.Exp(v);
                if (pTT[c] > 0.0)
                {
                    klRow += pTT[c] * (u - v);
                    dotPSPT += pTT[c] * (u - v);
                }
            }

            double hardRow = 0.0;
            double rowTargetSum = 0.0;
            if (hasLabels)
            {
                if (denseTargets is not null)
                {
                    for (int c = 0; c < cols; c++)
                    {
                        double yv = denseTargets[off + c];
                        rowTargetSum += yv;
                        if (yv != 0.0)
                            hardRow -= yv * (studentLogits[off + c] - lseS1);
                    }
                }
                else if (targetIndices is not null)
                {
                    int y = targetIndices[r];
                    if (y >= 0 && y < cols)
                        hardRow = -(studentLogits[off + y] - lseS1);
                }
            }

            totalLoss += softWeight * (klRow * tempSq) + effAlpha * hardRow;

            double softGradScale = softWeight * temperature / rows;
            double hardGradScale = effAlpha / rows;
            for (int c = 0; c < cols; c++)
            {
                double gs = softGradScale * (pST[c] - pTT[c]);
                if (hasLabels)
                {
                    double pS1 = Math.Exp(studentLogits[off + c] - maxS1 - Math.Log(sumS1));
                    if (denseTargets is not null)
                    {
                        gs += hardGradScale * (rowTargetSum * pS1 - denseTargets[off + c]);
                        if (gradY is not null)
                            gradY[off + c] = -hardGradScale * (studentLogits[off + c] - lseS1);
                    }
                    else if (targetIndices is not null)
                    {
                        int y = targetIndices[r];
                        if (y >= 0 && y < cols)
                            gs += hardGradScale * (pS1 - (c == y ? 1.0 : 0.0));
                    }
                }
                gradS[off + c] = gs;
                gradT[off + c] = softGradScale * pTT[c] * ((uArr[c] - vArr[c]) - dotPSPT);
            }
        }

        return (totalLoss / rows, gradS, gradT, gradY);
    }

    private static (double Loss, double[] GradStudent, double[] GradTopProbs)
        ReferenceSparseTopKTailDistillation(
            double[] studentLogits,
            double[] teacherTopProbs,
            int[] teacherTopIndices,
            double[]? denseTargets,
            int[]? targetIndices,
            int rows,
            int cols,
            int k,
            double temperature,
            double alpha)
    {
        bool hasLabels = alpha > 0.0 && (denseTargets is not null || targetIndices is not null);
        double effAlpha = hasLabels ? alpha : 0.0;
        double softWeight = hasLabels ? (1.0 - alpha) : 1.0;
        double invT = 1.0 / temperature;
        double tempSq = temperature * temperature;

        var gradS = new double[rows * cols];
        var gradQ = new double[rows * k];
        double totalLoss = 0.0;

        for (int r = 0; r < rows; r++)
        {
            int off = r * cols;
            int kOff = r * k;
            var isTop = new bool[cols];
            var topSlot = new int[cols];
            for (int c = 0; c < cols; c++) topSlot[c] = -1;
            for (int j = 0; j < k; j++)
            {
                int idx = teacherTopIndices[kOff + j];
                isTop[idx] = true;
                topSlot[idx] = j;
            }

            double maxST = double.NegativeInfinity;
            double maxS1 = double.NegativeInfinity;
            for (int c = 0; c < cols; c++)
            {
                maxST = Math.Max(maxST, studentLogits[off + c] * invT);
                maxS1 = Math.Max(maxS1, studentLogits[off + c]);
            }
            double sumST = 0.0, sumS1 = 0.0;
            for (int c = 0; c < cols; c++)
            {
                sumST += Math.Exp(studentLogits[off + c] * invT - maxST);
                sumS1 += Math.Exp(studentLogits[off + c] - maxS1);
            }
            double lseST = maxST + Math.Log(sumST);
            double lseS1 = maxS1 + Math.Log(sumS1);

            double mTeacher = 0.0;
            double rowKl = 0.0;
            for (int j = 0; j < k; j++)
            {
                int idx = teacherTopIndices[kOff + j];
                double q = teacherTopProbs[kOff + j];
                double stuLog = studentLogits[off + idx] * invT - lseST;
                mTeacher += q;
                if (q > 0.0)
                    rowKl += q * (Math.Log(q) - stuLog);
            }

            double qTail = 0.0;
            double logSTail = double.NegativeInfinity;
            if (k < cols)
            {
                qTail = Math.Max(0.0, 1.0 - mTeacher);
                double maxTailLog = double.NegativeInfinity;
                for (int c = 0; c < cols; c++)
                {
                    if (!isTop[c])
                        maxTailLog = Math.Max(maxTailLog, studentLogits[off + c] * invT - lseST);
                }
                double tailSum = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    if (!isTop[c])
                        tailSum += Math.Exp((studentLogits[off + c] * invT - lseST) - maxTailLog);
                }
                logSTail = maxTailLog + Math.Log(tailSum);
                if (qTail > 0.0)
                    rowKl += qTail * (Math.Log(qTail) - logSTail);
            }

            double hardRow = 0.0;
            double rowTargetSum = 0.0;
            if (hasLabels)
            {
                if (denseTargets is not null)
                {
                    for (int c = 0; c < cols; c++)
                    {
                        rowTargetSum += denseTargets[off + c];
                        if (denseTargets[off + c] != 0.0)
                            hardRow -= denseTargets[off + c] * (studentLogits[off + c] - lseS1);
                    }
                }
                else if (targetIndices is not null)
                {
                    int y = targetIndices[r];
                    if (y >= 0 && y < cols)
                        hardRow = -(studentLogits[off + y] - lseS1);
                }
            }

            totalLoss += softWeight * (rowKl * tempSq) + effAlpha * hardRow;

            double totalMass = k == cols ? mTeacher : (mTeacher + qTail);
            double softScale = softWeight * temperature / rows;
            double softProbScale = softWeight * tempSq / rows;
            double hardScale = effAlpha / rows;
            double dTailTerm = (k < cols && qTail > 0.0) ? (Math.Log(qTail) - logSTail + 1.0) : 0.0;

            for (int j = 0; j < k; j++)
            {
                int idx = teacherTopIndices[kOff + j];
                double q = teacherTopProbs[kOff + j];
                double stuLog = studentLogits[off + idx] * invT - lseST;
                double dTop = q > 0.0 ? (Math.Log(q) - stuLog + 1.0) : 0.0;
                gradQ[kOff + j] = softProbScale * (dTop - dTailTerm);
            }

            for (int c = 0; c < cols; c++)
            {
                double l = studentLogits[off + c] * invT - lseST;
                double pST = Math.Exp(l);
                double gs;
                if (isTop[c])
                {
                    gs = softScale * (totalMass * pST - teacherTopProbs[kOff + topSlot[c]]);
                }
                else
                {
                    double tailTarget = (k < cols && qTail > 0.0) ? qTail * Math.Exp(l - logSTail) : 0.0;
                    gs = softScale * (totalMass * pST - tailTarget);
                }

                if (hasLabels)
                {
                    double pS1 = Math.Exp(studentLogits[off + c] - lseS1);
                    if (denseTargets is not null)
                    {
                        gs += hardScale * (rowTargetSum * pS1 - denseTargets[off + c]);
                    }
                    else if (targetIndices is not null)
                    {
                        int y = targetIndices[r];
                        if (y >= 0 && y < cols)
                            gs += hardScale * (pS1 - (c == y ? 1.0 : 0.0));
                    }
                }
                gradS[off + c] = gs;
            }
        }

        return (totalLoss / rows, gradS, gradQ);
    }

    // =========================================================================
    // 2. Full-Vocabulary TensorDistillationKlCrossEntropy Tests
    // =========================================================================

    [Theory]
    [InlineData(4, 19, 1.0, 0.0, false, false)]
    [InlineData(4, 19, 2.5, 0.4, false, false)] // alpha > 0 with null labels -> pure 1.0 * soft loss
    [InlineData(5, 37, 2.0, 0.35, true, false)]
    [InlineData(5, 37, 3.0, 1.0, true, false)]  // alpha == 1.0 -> pure hard CE
    [InlineData(6, 53, 2.0, 0.25, false, true)] // int32 target indices including ignore_index = -1
    public void TensorDistillationKlCrossEntropy_FloatAndDouble_MatchAnalyticalReferenceToMachinePrecision(
        int rows,
        int cols,
        double temperature,
        double alpha,
        bool useDenseTargets,
        bool useIndexTargets)
    {
        var engine = new CpuEngine();
        var rng = new Random(1000 + rows * 31 + cols);

        var sDouble = RandomDoubles(rng, rows * cols, -3.5, 3.5);
        var tDouble = RandomDoubles(rng, rows * cols, -3.5, 3.5);
        double[]? yDouble = useDenseTargets ? RandomProbabilityRows(rng, rows, cols) : null;
        int[]? idxArr = null;
        if (useIndexTargets)
        {
            idxArr = new int[rows];
            for (int r = 0; r < rows; r++)
                idxArr[r] = (r % 3 == 1) ? -1 : ((r * 7 + 3) % cols);
        }

        var (refLoss, refGradS, refGradT, refGradY) = ReferenceFullDistillation(
            sDouble, tDouble, yDouble, idxArr, rows, cols, temperature, alpha);

        // Double check (<= 1e-12)
        var sTD = new Tensor<double>((double[])sDouble.Clone(), new[] { rows, cols });
        var tTD = new Tensor<double>((double[])tDouble.Clone(), new[] { rows, cols });
        var yTD = yDouble is not null ? new Tensor<double>((double[])yDouble.Clone(), new[] { rows, cols }) : null;
        var iT = idxArr is not null ? new Tensor<int>((int[])idxArr.Clone(), new[] { rows }) : null;

        using (var tapeD = new GradientTape<double>())
        {
            var lossD = engine.TensorDistillationKlCrossEntropy(sTD, tTD, yTD, iT, temperature, alpha);
            Assert.Empty(lossD._shape);
            Assert.True(Math.Abs(refLoss - lossD.GetDataArray()[0]) <= 1e-12,
                $"Double forward mismatch: expected {refLoss}, got {lossD.GetDataArray()[0]}");

            var sourcesD = yTD is not null ? new[] { sTD, tTD, yTD } : new[] { sTD, tTD };
            var gradsD = tapeD.ComputeGradients(lossD, sourcesD);
            AssertCloseDouble(refGradS, gradsD[sTD].GetDataArray(), 1e-12);
            AssertCloseDouble(refGradT, gradsD[tTD].GetDataArray(), 1e-12);
            AssertCloseDouble(
                refGradY ?? Array.Empty<double>(),
                yTD is not null ? gradsD[yTD].GetDataArray() : Array.Empty<double>(),
                1e-12);
        }

        // Float check (SIMD + parallel path)
        var sTF = new Tensor<float>(sDouble.Select(v => (float)v).ToArray(), new[] { rows, cols });
        var tTF = new Tensor<float>(tDouble.Select(v => (float)v).ToArray(), new[] { rows, cols });
        var yTF = yDouble is not null ? new Tensor<float>(yDouble.Select(v => (float)v).ToArray(), new[] { rows, cols }) : null;

        using (var tapeF = new GradientTape<float>())
        {
            var lossF = engine.TensorDistillationKlCrossEntropy(sTF, tTF, yTF, iT, temperature, alpha);
            Assert.Empty(lossF._shape);
            Assert.True(Math.Abs((float)refLoss - lossF.GetDataArray()[0]) <= 2e-5f,
                $"Float forward mismatch: expected {refLoss}, got {lossF.GetDataArray()[0]}");

            var sourcesF = yTF is not null ? new[] { sTF, tTF, yTF } : new[] { sTF, tTF };
            var gradsF = tapeF.ComputeGradients(lossF, sourcesF);
            AssertCloseFloat(refGradS.Select(v => (float)v).ToArray(), gradsF[sTF].GetDataArray(), 3e-5f);
            AssertCloseFloat(refGradT.Select(v => (float)v).ToArray(), gradsF[tTF].GetDataArray(), 3e-5f);
            AssertCloseFloat(
                refGradY is not null ? refGradY.Select(v => (float)v).ToArray() : Array.Empty<float>(),
                yTF is not null ? gradsF[yTF].GetDataArray() : Array.Empty<float>(),
                3e-5f);
        }
    }

    [Theory]
    [InlineData(4096)]
    [InlineData(50280)]
    public void TensorDistillationKlCrossEntropy_WideVocabularyAnd3DShapes_MatchReference(int vocab)
    {
        var engine = new CpuEngine();
        var rng = new Random(vocab);
        int batch = 2, seq = 2, rows = batch * seq;

        var sFloats = RandomFloats(rng, rows * vocab, -2.5f, 2.5f);
        var tFloats = RandomFloats(rng, rows * vocab, -2.5f, 2.5f);
        var indices = new[] { 17, -1, vocab / 2, vocab - 1 };

        var (refLoss, refGradS, _, _) = ReferenceFullDistillation(
            sFloats.Select(v => (double)v).ToArray(),
            tFloats.Select(v => (double)v).ToArray(),
            null,
            indices,
            rows,
            vocab,
            temperature: 2.0,
            alpha: 0.3);

        var student3D = new Tensor<float>(sFloats, new[] { batch, seq, vocab });
        var teacher3D = new Tensor<float>(tFloats, new[] { batch, seq, vocab });
        var targets2D = new Tensor<int>(indices, new[] { batch, seq });

        using var tape = new GradientTape<float>();
        var loss = engine.TensorDistillationKlCrossEntropy(student3D, teacher3D, null, targets2D, 2.0, 0.3);
        var grads = tape.ComputeGradients(loss, new[] { student3D });

        Assert.True(Math.Abs((float)refLoss - loss.GetDataArray()[0]) <= 2e-4f,
            $"Wide V={vocab} loss mismatch: expected {refLoss}, got {loss.GetDataArray()[0]}");
        Assert.Equal(new[] { batch, seq, vocab }, grads[student3D]._shape);
        AssertCloseFloat(refGradS.Select(v => (float)v).ToArray(), grads[student3D].GetDataArray(), 2e-4f);
    }

#if NET5_0_OR_GREATER
    [Fact]
    public void TensorDistillationKlCrossEntropy_HalfPrecisionDecomposedFallback_ProducesFiniteLossAndGrad()
    {
        var engine = new CpuEngine();
        var s = new Tensor<Half>(new[] { (Half)1.0f, (Half)(-0.5f), (Half)0.25f, (Half)(-1.0f), (Half)1.5f, (Half)0.0f }, new[] { 2, 3 });
        var t = new Tensor<Half>(new[] { (Half)1.2f, (Half)(-0.3f), (Half)0.1f, (Half)(-0.8f), (Half)1.1f, (Half)0.2f }, new[] { 2, 3 });
        var idx = new Tensor<int>(new[] { 0, 1 }, new[] { 2 });

        using var tape = new GradientTape<Half>();
        var loss = engine.TensorDistillationKlCrossEntropy(s, t, null, idx, 2.0, 0.25);
        var grads = tape.ComputeGradients(loss, new[] { s });

        float lv = (float)loss.GetDataArray()[0];
        Assert.True(!float.IsNaN(lv) && !float.IsInfinity(lv) && lv > 0f);
        Assert.All(grads[s].GetDataArray(), g => Assert.True(!Half.IsNaN(g) && !Half.IsInfinity(g)));
    }
#endif

    // =========================================================================
    // 3. Sparse (K + 1) Top-K + Tail-Bucket & Extreme Peaked Stability Tests
    // =========================================================================

    [Fact]
    public void TensorSparseTopKTailDistillationLoss_WhenKEqualsVocab_MatchesFullVocabularyDistillationBitForBit()
    {
        var engine = new CpuEngine();
        var rng = new Random(77);
        int rows = 4, cols = 29;
        double temperature = 2.2, alpha = 0.35;

        var sArr = RandomDoubles(rng, rows * cols, -3.0, 3.0);
        var tArr = RandomDoubles(rng, rows * cols, -3.0, 3.0);
        var idxArr = new[] { 3, -1, 17, 28 };

        var sD1 = new Tensor<double>((double[])sArr.Clone(), new[] { rows, cols });
        var tD1 = new Tensor<double>((double[])tArr.Clone(), new[] { rows, cols });
        var idxT = new Tensor<int>(idxArr, new[] { rows });

        double fullLoss;
        double[] fullGradS;
        using (var tape1 = new GradientTape<double>())
        {
            var l1 = engine.TensorDistillationKlCrossEntropy(sD1, tD1, null, idxT, temperature, alpha);
            fullLoss = l1.GetDataArray()[0];
            fullGradS = tape1.ComputeGradients(l1, new[] { sD1 })[sD1].GetDataArray();
        }

        var (topProbs, topIndices) = engine.TensorTemperatureSoftmaxTopK(tD1, temperature, cols);
        var sD2 = new Tensor<double>((double[])sArr.Clone(), new[] { rows, cols });
        using (var tape2 = new GradientTape<double>())
        {
            var l2 = engine.TensorSparseTopKTailDistillationLoss(sD2, topProbs, topIndices, null, idxT, temperature, alpha);
            var sparseGradS = tape2.ComputeGradients(l2, new[] { sD2 })[sD2].GetDataArray();

            Assert.True(Math.Abs(fullLoss - l2.GetDataArray()[0]) <= 1e-12);
            AssertCloseDouble(fullGradS, sparseGradS, 1e-12);
        }
    }

    [Theory]
    [InlineData(1, 257)]
    [InlineData(16, 257)]
    [InlineData(64, 1024)]
    [InlineData(128, 32768)]
    [InlineData(300, 512)] // K > 256 composed fallback
    public void TensorSparseTopKTailDistillationLoss_VaryingKAndWideVocab_MatchesReference(int k, int vocab)
    {
        var engine = new CpuEngine();
        var rng = new Random(3000 + k * 13 + vocab);
        int rows = 3;
        double temperature = 1.8, alpha = 0.25;

        var sFloats = RandomFloats(rng, rows * vocab, -2.5f, 2.5f);
        var tFloats = RandomFloats(rng, rows * vocab, -2.5f, 2.5f);
        var targetIndices = new[] { 0, -1, vocab - 1 };

        var teacherTensor = new Tensor<float>(tFloats, new[] { rows, vocab });
        var (topProbsF, topIndices) = engine.TensorTemperatureSoftmaxTopK(teacherTensor, temperature, k);

        var (refLoss, refGradS, refGradQ) = ReferenceSparseTopKTailDistillation(
            sFloats.Select(v => (double)v).ToArray(),
            topProbsF.GetDataArray().Select(v => (double)v).ToArray(),
            topIndices.GetDataArray(),
            null,
            targetIndices,
            rows,
            vocab,
            k,
            temperature,
            alpha);

        var studentF = new Tensor<float>(sFloats, new[] { rows, vocab });
        var targetsT = new Tensor<int>(targetIndices, new[] { rows });

        using var tape = new GradientTape<float>();
        var loss = engine.TensorSparseTopKTailDistillationLoss(
            studentF, topProbsF, topIndices, null, targetsT, temperature, alpha);
        var grads = tape.ComputeGradients(loss, new[] { studentF, topProbsF });

        Assert.True(Math.Abs((float)refLoss - loss.GetDataArray()[0]) <= 2e-4f,
            $"Sparse K={k}, V={vocab} loss mismatch: expected {refLoss}, got {loss.GetDataArray()[0]}");
        AssertCloseFloat(refGradS.Select(v => (float)v).ToArray(), grads[studentF].GetDataArray(), 2e-4f);
        AssertCloseFloat(refGradQ.Select(v => (float)v).ToArray(), grads[topProbsF].GetDataArray(), 5e-4f);
    }

    [Fact]
    public void TensorSparseTopKTailDistillationLoss_ExtremePeakedStudentDistribution_AvoidsCancellationAndNaN()
    {
        // Row 0: student puts exp(500)/sum ~ 1.0000000 on Top-K column 0 (1 - S_top == 0 in float32).
        // Row 1: student puts extreme logit +80 on unselected tail column 12 while Top-K columns are -80.
        // Row 2: teacher q_tail == 0 (sum_j q_j == 1.0) while student is peaked on Top-K column 1.
        var engine = new CpuEngine();
        int rows = 3, cols = 32, k = 4;
        var sData = new float[rows * cols];
        for (int i = 0; i < sData.Length; i++) sData[i] = -60f - (i % 7) * 0.5f;
        sData[0 * cols + 0] = 60f;  // 1 - S_top == 0 in float32, must trigger exact masked tail LSE
        sData[1 * cols + 12] = 60f; // peaked in tail
        sData[2 * cols + 1] = 70f;  // peaked in top-K with q_tail == 0

        var topIndices = new Tensor<int>(new[]
        {
            0, 1, 2, 3,
            0, 1, 2, 3,
            0, 1, 2, 3,
        }, new[] { rows, k });

        var topProbs = new Tensor<float>(new[]
        {
            0.50f, 0.20f, 0.10f, 0.05f, // q_tail = 0.15 > 0 while S_tail ~ exp(-120)
            0.40f, 0.25f, 0.15f, 0.10f, // q_tail = 0.10
            0.40f, 0.30f, 0.20f, 0.10f, // q_tail = 0.0
        }, new[] { rows, k });

        var (refLoss, refGradS, _) = ReferenceSparseTopKTailDistillation(
            sData.Select(v => (double)v).ToArray(),
            topProbs.GetDataArray().Select(v => (double)v).ToArray(),
            topIndices.GetDataArray(),
            null,
            new[] { 5, 2, -1 },
            rows,
            cols,
            k,
            temperature: 1.0,
            alpha: 0.2);

        var student = new Tensor<float>(sData, new[] { rows, cols });
        var targets = new Tensor<int>(new[] { 5, 2, -1 }, new[] { rows });

        using var tape = new GradientTape<float>();
        var loss = engine.TensorSparseTopKTailDistillationLoss(student, topProbs, topIndices, null, targets, 1.0, 0.2);
        var gradS = tape.ComputeGradients(loss, new[] { student })[student].GetDataArray();

        float lossVal = loss.GetDataArray()[0];
        Assert.True(!float.IsNaN(lossVal) && !float.IsInfinity(lossVal), $"Expected finite loss, got {lossVal}");
        Assert.All(gradS, g => Assert.True(!float.IsNaN(g) && !float.IsInfinity(g), $"Non-finite gradient {g}"));
        Assert.True(Math.Abs((float)refLoss - lossVal) <= 5e-4f, $"Expected {refLoss}, got {lossVal}");
        AssertCloseFloat(refGradS.Select(v => (float)v).ToArray(), gradS, 5e-4f);
    }

    // =========================================================================
    // 4. TensorTemperatureSoftmaxTopK Ordering, Tie-Breaking & Higher-Order Grad
    // =========================================================================

    [Theory]
    [InlineData(1, 512)]
    [InlineData(16, 4096)]
    [InlineData(128, 32768)]
    [InlineData(300, 512)]
    public void TensorTemperatureSoftmaxTopK_WideVocabAnd3D_ExactDescendingOrderAndTieBreaking(int k, int vocab)
    {
        var engine = new CpuEngine();
        var rng = new Random(900 + k + vocab);
        int b = 2, s = 2, rows = b * s;
        var logitsData = RandomFloats(rng, rows * vocab, -4f, 4f);
        // Inject exact ties at top of row 0 to verify deterministic ascending-index tie-breaking.
        logitsData[5] = 12.5f;
        logitsData[19] = 12.5f;
        logitsData[vocab - 3] = 12.5f;

        var logits = new Tensor<float>(logitsData, new[] { b, s, vocab });
        double temperature = 1.6;
        var (topProbs, topIndices) = engine.TensorTemperatureSoftmaxTopK(logits, temperature, k);

        Assert.Equal(new[] { b, s, k }, topProbs._shape);
        Assert.Equal(new[] { b, s, k }, topIndices._shape);

        var idxOut = topIndices.GetDataArray();
        var probOut = topProbs.GetDataArray();
        var expectedTop3 = new[] { 5, 19, vocab - 3 };
        int checkTop = Math.Min(k, expectedTop3.Length);
        Assert.Equal(expectedTop3.Take(checkTop).ToArray(), idxOut.Take(checkTop).ToArray());

        // Verify probabilities match exact full softmax at selected indices.
        var fullProbs = engine.TensorSoftmax(engine.TensorMultiplyScalar(logits, (float)(1.0 / temperature)), -1).GetDataArray();
        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < k; j++)
            {
                int col = idxOut[r * k + j];
                Assert.InRange(col, 0, vocab - 1);
                Assert.True(Math.Abs(fullProbs[r * vocab + col] - probOut[r * k + j]) <= 6e-6f);
            }
            for (int j = 1; j < k; j++)
            {
                Assert.True(probOut[r * k + j - 1] >= probOut[r * k + j] - 1e-7f);
            }
        }
    }

    [Fact]
    public void TensorTemperatureSoftmaxTopK_FirstAndSecondOrderGradients_MatchFiniteDifferences()
    {
        var engine = new CpuEngine();
        var xData = new[] { -1.2, 0.4, 1.9, -0.3, 0.9, 2.5, -0.8, 1.4, 0.1, -1.7 };
        var weights = new Tensor<double>(new[] { 1.3, -0.7, 0.5, 0.9, -1.1, 0.4 }, new[] { 2, 3 });
        var x = new Tensor<double>((double[])xData.Clone(), new[] { 2, 5 });

        double[] grad1, hvp;
        using (var outer = new GradientTape<double>())
        {
            Tensor<double> g1;
            using (var inner = new GradientTape<double>())
            {
                var (tp, _) = engine.TensorTemperatureSoftmaxTopK(x, 1.7, 3);
                var loss = engine.ReduceSum(engine.TensorMultiply(tp, weights), null);
                g1 = inner.ComputeGradients(loss, new[] { x }, createGraph: true)[x];
            }
            grad1 = g1.GetDataArray();
            var dir = new Tensor<double>(Enumerable.Range(0, 10).Select(i => 0.1 * (i + 1)).ToArray(), new[] { 2, 5 });
            var dot = engine.ReduceSum(engine.TensorMultiply(g1, dir), null);
            hvp = outer.ComputeGradients(dot, new[] { x })[x].GetDataArray();
        }

        const double eps = 1e-6;
        for (int i = 0; i < xData.Length; i++)
        {
            var xp = (double[])xData.Clone(); xp[i] += eps;
            var xm = (double[])xData.Clone(); xm[i] -= eps;
            var (tpP, _) = engine.TensorTemperatureSoftmaxTopK(new Tensor<double>(xp, new[] { 2, 5 }), 1.7, 3);
            var (tpM, _) = engine.TensorTemperatureSoftmaxTopK(new Tensor<double>(xm, new[] { 2, 5 }), 1.7, 3);
            double fP = engine.ReduceSum(engine.TensorMultiply(tpP, weights), null).GetDataArray()[0];
            double fM = engine.ReduceSum(engine.TensorMultiply(tpM, weights), null).GetDataArray()[0];
            double fd = (fP - fM) / (2.0 * eps);
            Assert.True(Math.Abs(fd - grad1[i]) <= 1e-7, $"Grad mismatch at {i}: fd={fd}, analytical={grad1[i]}");
            Assert.True(!double.IsNaN(hvp[i]) && !double.IsInfinity(hvp[i]));
        }
    }

    // =========================================================================
    // 5. DirectGpuTensorEngine + GraphMode Replay + In-Place add==true + Fusion
    // =========================================================================

    [Fact]
    public void DirectGpuTensorEngine_EagerAndGraphMode_DispatchesFusedKernelsReusesRowStatsAndAccumulatesInPlace()
    {
        using var fixture = new MockKdGpuFixture();
        var gpu = fixture.Engine;
        var cpu = new CpuEngine();
        var rng = new Random(2026);
        int rows = 4, cols = 33, k = 6;

        var sArr = RandomFloats(rng, rows * cols, -2f, 2f);
        var tArr = RandomFloats(rng, rows * cols, -2f, 2f);
        var targetIndices = new Tensor<int>(new[] { 2, -1, 15, 30 }, new[] { rows });

        // 1. Eager Teacher Top-K + Shared-Input Full + Sparse KD (exercises add == false then add == true via PeekDirectDeviceGradTarget).
        var sharedGpu = new Tensor<float>((float[])sArr.Clone(), new[] { rows, cols });
        var teacherGpu = new Tensor<float>((float[])tArr.Clone(), new[] { rows, cols });
        var (topPGpu, topIGpu) = gpu.TensorTemperatureSoftmaxTopK(teacherGpu, 2.0, k);
        Assert.Equal(1, fixture.State.TempSoftmaxTopKCalls);

        Tensor<float> gpuTotalLoss;
        Tensor<float> gpuSharedGrad;
        using (var tapeGpu = new GradientTape<float>())
        {
            var lFull = gpu.TensorDistillationKlCrossEntropy(sharedGpu, teacherGpu, null, targetIndices, 2.0, 0.3);
            var lSparse = gpu.TensorSparseTopKTailDistillationLoss(sharedGpu, topPGpu, topIGpu, null, targetIndices, 2.0, 0.3);
            gpuTotalLoss = gpu.TensorAdd(lFull, lSparse);
            gpuSharedGrad = tapeGpu.ComputeGradients(gpuTotalLoss, new[] { sharedGpu })[sharedGpu];
        }

        Assert.Equal(1, fixture.State.FullFwdCalls);
        Assert.Equal(1, fixture.State.FullBwdCalls);
        Assert.Equal(1, fixture.State.SparseFwdCalls);
        Assert.Equal(1, fixture.State.SparseBwdCalls);
        var sharedCpu = new Tensor<float>((float[])sArr.Clone(), new[] { rows, cols });
        var teacherCpu = new Tensor<float>((float[])tArr.Clone(), new[] { rows, cols });
        var (topPCpu, topICpu) = cpu.TensorTemperatureSoftmaxTopK(teacherCpu, 2.0, k);
        using (var tapeCpu = new GradientTape<float>())
        {
            var lFull = cpu.TensorDistillationKlCrossEntropy(sharedCpu, teacherCpu, null, targetIndices, 2.0, 0.3);
            var lSparse = cpu.TensorSparseTopKTailDistillationLoss(sharedCpu, topPCpu, topICpu, null, targetIndices, 2.0, 0.3);
            var cpuTotalLoss = cpu.TensorAdd(lFull, lSparse);
            var cpuSharedGrad = tapeCpu.ComputeGradients(cpuTotalLoss, new[] { sharedCpu })[sharedCpu];

            Assert.True(Math.Abs(cpuTotalLoss.ToArray()[0] - gpuTotalLoss.ToArray()[0]) <= 2e-5f);
            AssertCloseFloat(cpuSharedGrad.ToArray(), gpuSharedGrad.ToArray(), 3e-5f);
        }

        // 2. Compiled GraphMode Training Replay: verify node-owned RowStats buffer handle is reused across Steps.
        fixture.State.RowStatsHandles.Clear();
        var paramLogits = new Tensor<float>((float[])sArr.Clone(), new[] { rows, cols });
        var compiledComponents = new Tensor<float>(new[] { DistillationLossComponents.Count });
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            var cFull = gpu.TensorDistillationKlCrossEntropy(paramLogits, teacherGpu, null, targetIndices, 2.0, 0.3, compiledComponents);
            var cSparse = gpu.TensorSparseTopKTailDistillationLoss(paramLogits, topPGpu, topIGpu, null, targetIndices, 2.0, 0.3, compiledComponents);
            _ = gpu.TensorAdd(cFull, cSparse);
            plan = scope.CompileTraining(new[] { paramLogits });
        }

        using (plan)
        {
            var lossStep1 = plan.Step().ToArray()[0];

            // Mutate parameter logits in-place and replay
            var span = paramLogits.AsWritableSpan();
            for (int i = 0; i < span.Length; i++) span[i] *= -0.75f;
            paramLogits.IncrementVersion();

            var lossStep2 = plan.Step().ToArray()[0];
            Assert.NotEqual(lossStep1, lossStep2);
            Assert.Equal(4f * rows, compiledComponents.ToArray()[DistillationLossComponents.Rows]);
            Assert.True(fixture.State.RowStatsHandles.Count >= 2);
            Assert.Single(fixture.State.RowStatsHandles.Distinct());

            // Verify Step 2 matches CPU eager on mutated logits
            var cpuMutated = new Tensor<float>(paramLogits.ToArray(), new[] { rows, cols });
            using var verifyTape = new GradientTape<float>();
            var expectedFull2 = cpu.TensorDistillationKlCrossEntropy(cpuMutated, teacherCpu, null, targetIndices, 2.0, 0.3);
            var expectedSparse2 = cpu.TensorSparseTopKTailDistillationLoss(cpuMutated, topPCpu, topICpu, null, targetIndices, 2.0, 0.3);
            var expectedStep2 = cpu.TensorAdd(expectedFull2, expectedSparse2);
            var expectedGrad2 = verifyTape.ComputeGradients(expectedStep2, new[] { cpuMutated })[cpuMutated];

            Assert.True(Math.Abs(expectedStep2.ToArray()[0] - lossStep2) <= 2e-5f);
            AssertCloseFloat(expectedGrad2.ToArray(), plan.Gradients[0].ToArray(), 3e-5f);
        }

        // 3. Resident GPU Backward Scope: verify PeekDirectDeviceGradTarget writes add == false on 1st consumer and add == true on 2nd consumer.
        fixture.State.ObservedBackwardAddTrue = false;
        var residentStudent = new Tensor<float>((float[])sArr.Clone(), new[] { rows, cols });
        List<ILazyNode> residentNodes;
        using (var scope = GraphMode.Enable())
        {
            _ = gpu.TensorDistillationKlCrossEntropy(residentStudent, teacherGpu, null, targetIndices, 2.0, 0.3);
            _ = gpu.TensorSparseTopKTailDistillationLoss(residentStudent, topPGpu, topIGpu, null, targetIndices, 2.0, 0.3);
            residentNodes = new List<ILazyNode>(scope.Nodes);
        }

        var fullLazy = (LazyNode<float>)residentNodes[0];
        var sparseLazy = (LazyNode<float>)residentNodes[1];
        var outFull = new Tensor<float>(Array.Empty<int>());
        var outSparse = new Tensor<float>(Array.Empty<int>());
        var preAllocGrad = new Tensor<float>(new[] { rows, cols });
        var gradBuf = new MockGpuBuffer(new float[rows * cols]);
        gpu.BindResidentBuffer(preAllocGrad, gradBuf, fixture.Backend);
        var residentGrads = new Dictionary<Tensor<float>, Tensor<float>>(ReferenceEqualityComparer<Tensor<float>>.Instance)
        {
            [residentStudent] = preAllocGrad
        };
        var unitSeed = new Tensor<float>(new[] { 1f }, Array.Empty<int>());

        var leaves = new HashSet<Tensor<float>>(ReferenceEqualityComparer<Tensor<float>>.Instance) { residentStudent };
        int prevGen = DifferentiableOps.GradWriteGeneration;
        gpu.BeginGraphLifetime();
        try
        {
            using (DifferentiableOps.PushGradientLeafSources(leaves))
            using (gpu.EnterCompiledCapturePath())
            {
                DifferentiableOps.GradWriteGeneration = DifferentiableOps.NextGradWriteGeneration();
                fullLazy.Execute(gpu, outFull);
                sparseLazy.Execute(gpu, outSparse);
                fullLazy.BackwardFn?.Invoke(unitSeed, fullLazy.GetInputsArray(), outFull, fullLazy.SavedState ?? Array.Empty<object>(), gpu, residentGrads);
                sparseLazy.BackwardFn?.Invoke(unitSeed, sparseLazy.GetInputsArray(), outSparse, sparseLazy.SavedState ?? Array.Empty<object>(), gpu, residentGrads);
            }
        }
        finally
        {
            DifferentiableOps.GradWriteGeneration = prevGen;
            gpu.EndGraphLifetime();
        }

        Assert.True(fixture.State.ObservedBackwardAddTrue,
            "Second consumer of shared student logits in resident GPU backward must accumulate via PeekDirectDeviceGradTarget with add == true.");
        Assert.Same(gradBuf, residentGrads[residentStudent]._gpuBuffer);
    }

    [Fact]
    public void LogSoftmaxCrossEntropyFusionPattern_OnDirectGpuTensorEngine_DispatchesIFusedRowKernelBackend()
    {
        using var fixture = new MockKdGpuFixture();
        var gpu = fixture.Engine;
        var cpu = new CpuEngine();
        var rng = new Random(5150);
        int rows = 5, vocab = 41;

        var logitsInit = RandomFloats(rng, rows * vocab, -2.5f, 2.5f);
        var targetData = new float[rows * vocab];
        for (int r = 0; r < rows; r++)
        {
            if (r == 2) continue; // all-zero masked padding row
            int c0 = (r * 9 + 4) % vocab;
            targetData[r * vocab + c0] = 0.75f;
            targetData[r * vocab + ((c0 + 3) % vocab)] = 0.25f;
        }

        var logitsGpu = new Tensor<float>((float[])logitsInit.Clone(), new[] { rows, vocab });
        var targetGpu = new Tensor<float>((float[])targetData.Clone(), new[] { rows, vocab });

        List<ILazyNode> compiledNodes;
        using (var scope = GraphMode.Enable())
        {
            var logP = gpu.TensorLogSoftmax(logitsGpu, 1);
            var perRow = gpu.ReduceSum(gpu.TensorMultiply(targetGpu, logP), new[] { 1 }, keepDims: false);
            _ = gpu.TensorNegate(gpu.ReduceMean(perRow, new[] { 0 }, keepDims: false));
            compiledNodes = new LazyGraphCompiler(forTraining: true).Compile(scope.Nodes);
        }

        Assert.Single(compiledNodes);
        Assert.Equal("FusedLogSoftmaxCrossEntropy", compiledNodes[0].OpName);

        var fusedNode = (LazyNode<float>)compiledNodes[0];
        fixture.State.LogSoftmaxCeFwdCalls = 0;
        fixture.State.LogSoftmaxCeRowMaxHandles.Clear();
        var gpuLossOut = new Tensor<float>(Array.Empty<int>());
        fusedNode.Execute(gpu, gpuLossOut);
        fusedNode.Execute(gpu, gpuLossOut); // replay reuses node-owned stats buffers
        Assert.Equal(2, fixture.State.LogSoftmaxCeFwdCalls);
        Assert.Single(fixture.State.LogSoftmaxCeRowMaxHandles.Distinct());
        var seed = new Tensor<float>(new[] { 1.5f }, Array.Empty<int>());
        var gpuGrads = new Dictionary<Tensor<float>, Tensor<float>>(ReferenceEqualityComparer<Tensor<float>>.Instance);
        fusedNode.BackwardFn?.Invoke(
            seed,
            fusedNode.GetInputsArray(),
            gpuLossOut,
            fusedNode.SavedState ?? Array.Empty<object>(),
            gpu,
            gpuGrads);
        Assert.Equal(1, fixture.State.LogSoftmaxCeBwdCalls);

        // Verify against CPU reference
        var logitsCpu = new Tensor<float>((float[])logitsInit.Clone(), new[] { rows, vocab });
        var targetCpu = new Tensor<float>((float[])targetData.Clone(), new[] { rows, vocab });
        using var cpuTape = new GradientTape<float>();
        var cpuLogP = cpu.TensorLogSoftmax(logitsCpu, 1);
        var cpuPerRow = cpu.ReduceSum(cpu.TensorMultiply(targetCpu, cpuLogP), new[] { 1 }, keepDims: false);
        var cpuLoss = cpu.TensorNegate(cpu.ReduceMean(cpuPerRow, new[] { 0 }, keepDims: false));
        var cpuGrads = cpuTape.ComputeGradients(
            cpuLoss,
            new[] { logitsCpu, targetCpu },
            createGraph: false,
            seedOverride: new[] { new KeyValuePair<Tensor<float>, Tensor<float>>(cpuLoss, new Tensor<float>(new[] { 1.5f }, Array.Empty<int>())) });

        Assert.True(Math.Abs(cpuLoss.ToArray()[0] - gpuLossOut.ToArray()[0]) <= 2e-5f);
        AssertCloseFloat(cpuGrads[logitsCpu].ToArray(), gpuGrads[logitsGpu].ToArray(), 5e-5f);
        AssertCloseFloat(cpuGrads[targetCpu].ToArray(), gpuGrads[targetGpu].ToArray(), 5e-5f);
    }

    // =========================================================================
    // 6. All-6-Backend Kernel Source, WGSL Invariant & CPU NVRTC/SPIR-V Gates
    // =========================================================================

    [Fact]
    public void AllSixBackends_ContainEveryKnowledgeDistillationKernelAndSatisfyShaderInvariants()
    {
        foreach (string entry in ExpectedKernelEntryPoints)
        {
            Assert.Contains(entry, CudaBackend.KnowledgeDistillationCudaSource);
            Assert.Contains(entry, HipBackend.KnowledgeDistillationHipSource);
            Assert.Contains(entry, OpenClBackend.KnowledgeDistillationOpenClSource);
            Assert.Contains(entry, MetalBackend.MslKnowledgeDistillationSource);
        }

        string[] glslShaders =
        {
            VulkanBackend.GlslKdReduceLossStrided,
            VulkanBackend.GlslKdFullFwdDense,
            VulkanBackend.GlslKdFullFwdIndex,
            VulkanBackend.GlslKdFullBwdDense,
            VulkanBackend.GlslKdFullBwdIndex,
            VulkanBackend.GlslKdSparseFwdDense,
            VulkanBackend.GlslKdSparseFwdIndex,
            VulkanBackend.GlslKdSparseBwdDense,
            VulkanBackend.GlslKdSparseBwdIndex,
            VulkanBackend.GlslKdTempSoftmaxTopK,
            VulkanBackend.GlslKdAccumulateComponents,
            VulkanBackend.GlslKdSparseBwdTeacher,
        };
        Assert.Equal(12, glslShaders.Length);
        foreach (string glsl in glslShaders)
        {
            Assert.StartsWith("#version 450", glsl);
            Assert.Contains("void main()", glsl);
            AssertBalancedDelimiters(glsl);
        }

#if NET7_0_OR_GREATER
        string[] wgslShaders =
        {
            WebGpuBackend.WgslKdReduceLossStrided,
            WebGpuBackend.WgslKdFullFwdDense,
            WebGpuBackend.WgslKdFullFwdIndex,
            WebGpuBackend.WgslKdFullBwdDense,
            WebGpuBackend.WgslKdFullBwdIndex,
            WebGpuBackend.WgslKdSparseFwdDense,
            WebGpuBackend.WgslKdSparseFwdIndex,
            WebGpuBackend.WgslKdSparseBwdDense,
            WebGpuBackend.WgslKdSparseBwdIndex,
            WebGpuBackend.WgslKdTempSoftmaxTopK,
            WebGpuBackend.WgslKdAccumulateComponents,
            WebGpuBackend.WgslKdSparseBwdTeacher,
        };
        Assert.Equal(12, wgslShaders.Length);
        foreach (string wgsl in wgslShaders)
        {
            Assert.Contains("@compute @workgroup_size(256)", wgsl);
            Assert.Contains("fn main(", wgsl);
            Assert.DoesNotContain("?", wgsl);
            AssertBalancedDelimiters(wgsl);

            int storageCount = wgsl.Split(new[] { "var<storage" }, StringSplitOptions.None).Length - 1;
            Assert.InRange(storageCount, 2, 7);
        }
        Assert.Contains("workgroupUniformLoad", WebGpuBackend.WgslKdSparseFwdDense);
        Assert.Contains("workgroupUniformLoad", WebGpuBackend.WgslKdSparseFwdIndex);
        Assert.Contains("storageBarrier()", WebGpuBackend.WgslKdSparseBwdDense);
        Assert.Contains("storageBarrier()", WebGpuBackend.WgslKdSparseBwdIndex);
#endif
    }

    [SkippableFact]
    public void VulkanKnowledgeDistillationGlslShaders_AllCompileToSpirvOnCpu()
    {
        VulkanGlslCompiler? compiler = null;
        try
        {
            compiler = new VulkanGlslCompiler();
        }
        catch (Exception ex) when (ex is DllNotFoundException or TypeInitializationException or BadImageFormatException)
        {
            compiler = null;
        }
        Skip.If(compiler is null || !compiler.IsAvailable, "libshaderc is unavailable on this host.");

        using (compiler)
        {
            (string Name, string Source)[] shaders =
            {
                (nameof(VulkanBackend.GlslKdReduceLossStrided), VulkanBackend.GlslKdReduceLossStrided),
                (nameof(VulkanBackend.GlslKdFullFwdDense), VulkanBackend.GlslKdFullFwdDense),
                (nameof(VulkanBackend.GlslKdFullFwdIndex), VulkanBackend.GlslKdFullFwdIndex),
                (nameof(VulkanBackend.GlslKdFullBwdDense), VulkanBackend.GlslKdFullBwdDense),
                (nameof(VulkanBackend.GlslKdFullBwdIndex), VulkanBackend.GlslKdFullBwdIndex),
                (nameof(VulkanBackend.GlslKdSparseFwdDense), VulkanBackend.GlslKdSparseFwdDense),
                (nameof(VulkanBackend.GlslKdSparseFwdIndex), VulkanBackend.GlslKdSparseFwdIndex),
                (nameof(VulkanBackend.GlslKdSparseBwdDense), VulkanBackend.GlslKdSparseBwdDense),
                (nameof(VulkanBackend.GlslKdSparseBwdIndex), VulkanBackend.GlslKdSparseBwdIndex),
                (nameof(VulkanBackend.GlslKdTempSoftmaxTopK), VulkanBackend.GlslKdTempSoftmaxTopK),
                (nameof(VulkanBackend.GlslKdAccumulateComponents), VulkanBackend.GlslKdAccumulateComponents),
                (nameof(VulkanBackend.GlslKdSparseBwdTeacher), VulkanBackend.GlslKdSparseBwdTeacher),
            };

            foreach (var (name, source) in shaders)
            {
                uint[]? spirv = compiler.CompileToSpirv(source);
                Assert.NotNull(spirv);
                Assert.True(spirv.Length > 5, $"{name} failed SPIR-V compilation: {compiler.LastError}");
                Assert.Equal(0x07230203u, spirv[0]);
            }
        }
    }

    [SkippableFact]
    public void CudaAndHipKnowledgeDistillationSources_CompileViaNvrtcOnCpuWithoutTouchingGpu()
    {
        Skip.IfNot(NvrtcNativeBindings.IsAvailable, "NVRTC CPU compiler library is not available on this host.");

        CompileWithNvrtc(CudaBackend.KnowledgeDistillationCudaSource, "kd_cuda");
        string hipAsCuda =
            "#define hipThreadIdx_x threadIdx.x\n" +
            "#define hipBlockIdx_x blockIdx.x\n" +
            "#define hipGridDim_x gridDim.x\n" +
            "#define __shfl_down(val, off) __shfl_down_sync(0xffffffffu, (val), (off))\n" +
            HipBackend.KnowledgeDistillationHipSource;
        CompileWithNvrtc(hipAsCuda, "kd_hip");
    }

    [Fact]
    public void ValidationGuards_RejectInvalidInputsCleanly()
    {
        var engine = new CpuEngine();
        var s = new Tensor<float>(new float[6], new[] { 2, 3 });
        var t = new Tensor<float>(new float[6], new[] { 2, 3 });
        var y = new Tensor<float>(new float[6], new[] { 2, 3 });
        var idx = new Tensor<int>(new[] { 0, 1 }, new[] { 2 });

        Assert.Throws<ArgumentOutOfRangeException>(() => engine.TensorDistillationKlCrossEntropy(s, t, null, null, 0.0, 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => engine.TensorDistillationKlCrossEntropy(s, t, null, null, 1.0, -0.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => engine.TensorDistillationKlCrossEntropy(s, t, null, null, 1.0, 1.1));
        Assert.Throws<ArgumentException>(() => engine.TensorDistillationKlCrossEntropy(s, t, y, idx, 1.0, 0.5));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            engine.TensorDistillationKlCrossEntropy(s, t, null, new Tensor<int>(new[] { 0, 3 }, new[] { 2 }), 1.0, 0.5));

        var dupIdx = new Tensor<int>(new[] { 1, 1, 0, 2 }, new[] { 2, 2 });
        var q = new Tensor<float>(new[] { 0.5f, 0.3f, 0.6f, 0.2f }, new[] { 2, 2 });
        Assert.Throws<ArgumentException>(() => engine.TensorSparseTopKTailDistillationLoss(s, q, dupIdx, null, null, 1.0, 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => engine.TensorTemperatureSoftmaxTopK(s, 1.0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => engine.TensorTemperatureSoftmaxTopK(s, 1.0, 4));
    }

    [Theory]
    [InlineData(2)]
    [InlineData(16)]
    public void ExtremeFiniteLogits_WithSubUnitTemperature_ProduceFiniteLossAndGradients(int cols)
    {
        var cpu = new CpuEngine();
        using var mockGpu = new MockKdGpuFixture();
        double temperature = 0.5;
        double alpha = 0.25;

        var sArr = new float[2 * cols];
        var tArr = new float[2 * cols];
        sArr[0] = float.MaxValue;
        tArr[0] = float.MaxValue;
        sArr[cols + (cols - 1)] = float.MaxValue * 0.5f;
        tArr[cols + 0] = float.MaxValue;

        foreach (IEngine eng in new IEngine[] { cpu, mockGpu.Engine })
        {
            var s = new Tensor<float>((float[])sArr.Clone(), new[] { 2, cols });
            var t = new Tensor<float>((float[])tArr.Clone(), new[] { 2, cols });
            var targets = new Tensor<int>(new[] { 0, -1 }, new[] { 2 });

            using (var tape = new GradientTape<float>())
            {
                var loss = eng.TensorDistillationKlCrossEntropy(s, t, null, targets, temperature, alpha);
                float lossVal = loss.ToArray()[0];
                Assert.True(!float.IsNaN(lossVal) && !float.IsInfinity(lossVal), $"Full KD non-finite loss ({eng.GetType().Name}, cols={cols}): {lossVal}");

                var grads = tape.ComputeGradients(loss, new[] { s, t });
                Assert.All(grads[s].ToArray(), g => Assert.True(!float.IsNaN(g) && !float.IsInfinity(g)));
                Assert.All(grads[t].ToArray(), g => Assert.True(!float.IsNaN(g) && !float.IsInfinity(g)));
            }

            var (topProbs, topIndices) = eng.TensorTemperatureSoftmaxTopK(t, temperature, Math.Min(2, cols));
            Assert.All(topProbs.ToArray(), p => Assert.True(!float.IsNaN(p) && !float.IsInfinity(p)));
            Assert.Equal(0, topIndices.ToArray()[0]);

            var sSparse = new Tensor<float>((float[])sArr.Clone(), new[] { 2, cols });
            using (var tapeSparse = new GradientTape<float>())
            {
                var sparseLoss = eng.TensorSparseTopKTailDistillationLoss(
                    sSparse, topProbs, topIndices, null, targets, temperature, alpha);
                float sparseVal = sparseLoss.ToArray()[0];
                Assert.True(!float.IsNaN(sparseVal) && !float.IsInfinity(sparseVal));
                var sGrads = tapeSparse.ComputeGradients(sparseLoss, new[] { sSparse });
                Assert.All(sGrads[sSparse].ToArray(), g => Assert.True(!float.IsNaN(g) && !float.IsInfinity(g)));
            }
        }
    }

    [Fact]
    public void IndexValidation_RejectsDuplicateAndOutOfRangeIndices_AcrossCpuDecomposedAndDirectGpu()
    {
        var cpu = new CpuEngine();
        using var mockGpu = new MockKdGpuFixture();

        foreach (IEngine eng in new IEngine[] { cpu, mockGpu.Engine })
        {
            var s = new Tensor<float>(new float[6], new[] { 2, 3 });
            var t = new Tensor<float>(new float[6], new[] { 2, 3 });
            var q = new Tensor<float>(new[] { 0.6f, 0.3f, 0.5f, 0.4f }, new[] { 2, 2 });
            var validTop = new Tensor<int>(new[] { 0, 1, 1, 2 }, new[] { 2, 2 });
            var badTarget = new Tensor<int>(new[] { 0, 3 }, new[] { 2 });

            // Even when alpha == 0.0, out-of-bounds targetIndices must throw consistently.
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                eng.TensorDistillationKlCrossEntropy(s, t, null, badTarget, 1.0, 0.0));
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                eng.TensorSparseTopKTailDistillationLoss(s, q, validTop, null, badTarget, 1.0, 0.0));

            // Negative, out-of-range, and duplicate teacherTopIndices must throw on both CPU and DirectGpu.
            var negTop = new Tensor<int>(new[] { -1, 1, 0, 2 }, new[] { 2, 2 });
            var oobTop = new Tensor<int>(new[] { 0, 3, 0, 2 }, new[] { 2, 2 });
            var dupTop = new Tensor<int>(new[] { 2, 2, 0, 1 }, new[] { 2, 2 });

            Assert.Throws<ArgumentOutOfRangeException>(() =>
                eng.TensorSparseTopKTailDistillationLoss(s, q, negTop, null, null, 1.0, 0.0));
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                eng.TensorSparseTopKTailDistillationLoss(s, q, oobTop, null, null, 1.0, 0.0));
            Assert.Throws<ArgumentException>(() =>
                eng.TensorSparseTopKTailDistillationLoss(s, q, dupTop, null, null, 1.0, 0.0));
        }

#if NET5_0_OR_GREATER
        var sHalf = new Tensor<Half>(new Half[6], new[] { 2, 3 });
        var tHalf = new Tensor<Half>(new Half[6], new[] { 2, 3 });
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            cpu.TensorDistillationKlCrossEntropy(sHalf, tHalf, null, new Tensor<int>(new[] { 0, 3 }, new[] { 2 }), 1.0, 0.0));
#endif
    }

    [Fact]
    public void GraphMode_NonContiguousTransposedInputs_UpdateOnSecondReplay()
    {
        var cpu = new CpuEngine();
        using var mockGpu = new MockKdGpuFixture();

        foreach (IEngine eng in new IEngine[] { cpu, mockGpu.Engine })
        {
            var rawS = new Tensor<float>(new[] { 1.0f, -0.5f, 0.2f, -1.0f, 0.8f, 0.4f }, new[] { 3, 2 });
            var rawT = new Tensor<float>(new[] { 0.3f, 1.2f, -0.4f, 0.9f, -0.2f, -0.7f }, new[] { 3, 2 });

            // Scoped to this context: a process-wide swap would hand the mock engine to tests running in parallel.
            System.IDisposable? engineScope = null;
            try
            {
                engineScope = AiDotNetEngine.UseInCurrentContext(eng);
                AiDotNet.Tensors.Engines.Compilation.ICompiledPlan<float> plan;
                using (var scope = GraphMode.Enable())
                {
                    var sView = eng.TensorTranspose(rawS); // non-contiguous [2, 3]
                    var tView = eng.TensorTranspose(rawT); // non-contiguous [2, 3]
                    var outLoss = eng.TensorDistillationKlCrossEntropy(sView, tView, null, null, 1.5, 0.0);
                    plan = scope.CompileInference<float>(outLoss);
                }

                using (plan)
                {
                    float loss1 = plan.Execute().ToArray()[0];
                    rawS[0, 0] = -3.5f;
                    rawS[2, 1] = 4.2f;
                    float loss2 = plan.Execute().ToArray()[0];

                    float expected2 = cpu.TensorDistillationKlCrossEntropy(
                        cpu.TensorTranspose(rawS), cpu.TensorTranspose(rawT), null, null, 1.5, 0.0).ToArray()[0];

                    Assert.NotEqual(loss1, loss2);
                    Assert.True(Math.Abs(expected2 - loss2) <= 2e-5f, $"Expected {expected2}, got {loss2} on {eng.GetType().Name}");
                }
            }
            finally
            {
                engineScope?.Dispose();
            }
        }
    }

    [Fact]
    public void GraphMode_TemperatureSoftmaxTopK_ConsumingOnlyTopIndices_SchedulesProducerCleanly()
    {
        var cpu = new CpuEngine();
        using var mockGpu = new MockKdGpuFixture();

        foreach (IEngine eng in new IEngine[] { cpu, mockGpu.Engine })
        {
            var teacher = new Tensor<float>(new[]
            {
                0.1f, 3.5f, -1.0f, 1.2f,
                2.8f, -0.5f, 0.9f, -2.0f,
            }, new[] { 2, 4 });
            var table = new Tensor<float>(new[] { 10f, 20f, 30f, 40f }, new[] { 4 });

            Tensor<float> gathered;
            using (var scope = GraphMode.Enable())
            {
                var (_, topIndices) = eng.TensorTemperatureSoftmaxTopK(teacher, 1.5, 2);
                var flatIdx = eng.Reshape(topIndices, new[] { 4 });
                gathered = eng.TensorGather(table, flatIdx, 0);
            }

            // Row 0 top-2 indices: [1, 3] -> [20, 40]; Row 1 top-2 indices: [0, 2] -> [10, 30]
            AssertCloseFloat(new[] { 20f, 40f, 10f, 30f }, gathered.ToArray(), 1e-6f);
        }
    }

    [Fact]
    public void GraphMode_TemperatureSoftmaxTopK_ReallocatesIndicesOwnerCleanlyAfterGpuBindingCleared()
    {
        using var mockGpu = new MockKdGpuFixture();
        var eng = mockGpu.Engine;
        // Scoped to this context: a process-wide swap would hand the mock engine to tests running in parallel.
        System.IDisposable? engineScope = null;
        try
        {
            engineScope = AiDotNetEngine.UseInCurrentContext(eng);
            var teacher = new Tensor<float>(new[]
            {
                0.1f, 3.5f, -1.0f, 1.2f,
                2.8f, -0.5f, 0.9f, -2.0f,
            }, new[] { 2, 4 });

            Tensor<int> heldIndices;
            AiDotNet.Tensors.Engines.Compilation.ICompiledPlan<float> plan;
            using (var scope = GraphMode.Enable())
            {
                var (topProbs, topIndices) = eng.TensorTemperatureSoftmaxTopK(teacher, 1.5, 2);
                heldIndices = topIndices;
                plan = scope.CompileInference<float>(topProbs, teacher);
            }

            using (plan)
            {
                _ = plan.Execute();
                Assert.Equal(new[] { 1, 3, 0, 2 }, heldIndices.ToArray());

                // Force indicesHolder down the second-allocation path while _storage already holds the first owner
                // (simulating ClearGpuBinding / dynamic shape growth / backend rebind).
                heldIndices._gpuBuffer = null;
                heldIndices._gpuBackend = null;
                heldIndices._gpuBufferContainsRawInt32 = false;

                teacher[0, 1] = -5.0f;
                teacher[0, 3] = 6.0f;
                teacher[0, 2] = 4.0f;
                teacher[1, 0] = -5.0f;
                teacher[1, 1] = 7.0f;
                teacher[1, 3] = 5.0f;

                _ = plan.Execute();
                Assert.Equal(new[] { 3, 2, 1, 3 }, heldIndices.ToArray());
            }
        }
        finally
        {
            engineScope?.Dispose();
        }
    }

    [SkippableFact]
    public void RealDirectGpuHardware_FusedKnowledgeDistillationAndTopK_MatchCpuReference()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGPU hardware backend is enabled in this environment.");

        var cpu = new CpuEngine();
        var rng = new Random(2026);
        int b = 2, seq = 3, vocab = 64, rows = b * seq, k = 8;
        double temperature = 2.0, alpha = 0.3;

        var sArr = RandomFloats(rng, rows * vocab, -3.0f, 3.0f);
        var tArr = RandomFloats(rng, rows * vocab, -3.0f, 3.0f);
        var idxArr = new[] { 5, -1, 17, 0, vocab - 1, 31 };

        var sCpu = new Tensor<float>((float[])sArr.Clone(), new[] { b, seq, vocab });
        var tCpu = new Tensor<float>((float[])tArr.Clone(), new[] { b, seq, vocab });
        var iCpu = new Tensor<int>((int[])idxArr.Clone(), new[] { b, seq });

        var sGpu = new Tensor<float>((float[])sArr.Clone(), new[] { b, seq, vocab });
        var tGpu = new Tensor<float>((float[])tArr.Clone(), new[] { b, seq, vocab });
        var iGpu = new Tensor<int>((int[])idxArr.Clone(), new[] { b, seq });

        float cpuFullLoss;
        float[] cpuFullGrad;
        using (var tape = new GradientTape<float>())
        {
            var l = cpu.TensorDistillationKlCrossEntropy(sCpu, tCpu, null, iCpu, temperature, alpha);
            cpuFullLoss = l.ToArray()[0];
            cpuFullGrad = tape.ComputeGradients(l, new[] { sCpu })[sCpu].ToArray();
        }

        using (var tape = new GradientTape<float>())
        {
            var l = gpu.TensorDistillationKlCrossEntropy(sGpu, tGpu, null, iGpu, temperature, alpha);
            float gpuFullLoss = l.ToArray()[0];
            var gpuFullGrad = tape.ComputeGradients(l, new[] { sGpu })[sGpu].ToArray();
            Assert.True(Math.Abs(cpuFullLoss - gpuFullLoss) <= 1e-4f, $"Full KD loss diff: cpu={cpuFullLoss}, gpu={gpuFullLoss}");
            AssertCloseFloat(cpuFullGrad, gpuFullGrad, 2e-4f);
        }

        var (cpuTopP, cpuTopI) = cpu.TensorTemperatureSoftmaxTopK(tCpu, temperature, k);
        var (gpuTopP, gpuTopI) = gpu.TensorTemperatureSoftmaxTopK(tGpu, temperature, k);
        Assert.Equal(cpuTopI.ToArray(), gpuTopI.ToArray());
        AssertCloseFloat(cpuTopP.ToArray(), gpuTopP.ToArray(), 1e-4f);

        var sCpu2 = new Tensor<float>((float[])sArr.Clone(), new[] { b, seq, vocab });
        var sGpu2 = new Tensor<float>((float[])sArr.Clone(), new[] { b, seq, vocab });
        float cpuSparseLoss;
        float[] cpuSparseGrad;
        using (var tape = new GradientTape<float>())
        {
            var l = cpu.TensorSparseTopKTailDistillationLoss(sCpu2, cpuTopP, cpuTopI, null, iCpu, temperature, alpha);
            cpuSparseLoss = l.ToArray()[0];
            cpuSparseGrad = tape.ComputeGradients(l, new[] { sCpu2 })[sCpu2].ToArray();
        }

        using (var tape = new GradientTape<float>())
        {
            var l = gpu.TensorSparseTopKTailDistillationLoss(sGpu2, gpuTopP, gpuTopI, null, iGpu, temperature, alpha);
            float gpuSparseLoss = l.ToArray()[0];
            var gpuSparseGrad = tape.ComputeGradients(l, new[] { sGpu2 })[sGpu2].ToArray();
            Assert.True(Math.Abs(cpuSparseLoss - gpuSparseLoss) <= 1e-4f, $"Sparse KD loss diff: cpu={cpuSparseLoss}, gpu={gpuSparseLoss}");
            AssertCloseFloat(cpuSparseGrad, gpuSparseGrad, 2e-4f);
        }

        // Also verify GraphMode second-allocation owner replacement on live GPU hardware.
        // Scoped to this context: a process-wide swap would hand the mock engine to tests running in parallel.
        System.IDisposable? engineScope = null;
        try
        {
            engineScope = AiDotNetEngine.UseInCurrentContext(gpu);
            Tensor<int> liveHeldIdx;
            AiDotNet.Tensors.Engines.Compilation.ICompiledPlan<float> livePlan;
            using (var scope = GraphMode.Enable())
            {
                var (tp, ti) = gpu.TensorTemperatureSoftmaxTopK(tGpu, temperature, k);
                liveHeldIdx = ti;
                livePlan = scope.CompileInference<float>(tp, tGpu);
            }

            using (livePlan)
            {
                _ = livePlan.Execute();
                Assert.Equal(cpuTopI.ToArray(), liveHeldIdx.ToArray());

                liveHeldIdx._gpuBuffer = null;
                liveHeldIdx._gpuBackend = null;
                liveHeldIdx._gpuBufferContainsRawInt32 = false;

                _ = livePlan.Execute();
                Assert.Equal(cpuTopI.ToArray(), liveHeldIdx.ToArray());
            }
        }
        finally
        {
            engineScope?.Dispose();
        }
    }

    // =========================================================================
    // Helpers & CPU-Backed Mock DirectGpu Fixture (Zero Hardware Touch)
    // =========================================================================

    private static void CompileWithNvrtc(string source, string name)
    {
        IntPtr prog = IntPtr.Zero;
        Assert.Equal(NvrtcResult.Success,
            NvrtcNativeBindings.nvrtcCreateProgram(ref prog, source, name, 0, IntPtr.Zero, IntPtr.Zero));
        try
        {
            var res = NvrtcNativeBindings.nvrtcCompileProgram(prog, 1, new[] { "--gpu-architecture=compute_75" });
            if (res != NvrtcResult.Success)
            {
                NvrtcNativeBindings.nvrtcGetProgramLogSize(prog, out nuint logSize);
                string log = string.Empty;
                if (logSize > 1)
                {
                    IntPtr buf = System.Runtime.InteropServices.Marshal.AllocHGlobal((int)logSize);
                    try
                    {
                        NvrtcNativeBindings.nvrtcGetProgramLog(prog, buf);
                        log = System.Runtime.InteropServices.Marshal.PtrToStringAnsi(buf) ?? string.Empty;
                    }
                    finally
                    {
                        System.Runtime.InteropServices.Marshal.FreeHGlobal(buf);
                    }
                }
                Assert.Fail($"{name} NVRTC compile failed ({res}):\n{log}");
            }
        }
        finally
        {
            NvrtcNativeBindings.nvrtcDestroyProgram(ref prog);
        }
    }

    private static void AssertBalancedDelimiters(string src)
    {
        int braces = 0, parens = 0, brackets = 0;
        foreach (char ch in src)
        {
            if (ch == '{') braces++;
            else if (ch == '}') braces--;
            else if (ch == '(') parens++;
            else if (ch == ')') parens--;
            else if (ch == '[') brackets++;
            else if (ch == ']') brackets--;
            Assert.True(braces >= 0 && parens >= 0 && brackets >= 0, "Unbalanced closing delimiter in shader.");
        }
        Assert.Equal(0, braces);
        Assert.Equal(0, parens);
        Assert.Equal(0, brackets);
    }

    private static double[] RandomDoubles(Random rng, int len, double lo, double hi)
    {
        var arr = new double[len];
        for (int i = 0; i < len; i++) arr[i] = lo + (hi - lo) * rng.NextDouble();
        return arr;
    }

    private static float[] RandomFloats(Random rng, int len, float lo, float hi)
    {
        var arr = new float[len];
        for (int i = 0; i < len; i++) arr[i] = lo + (hi - lo) * (float)rng.NextDouble();
        return arr;
    }

    private static double[] RandomProbabilityRows(Random rng, int rows, int cols)
    {
        var arr = new double[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            double sum = 0.0;
            for (int c = 0; c < cols; c++)
            {
                double v = 0.05 + rng.NextDouble();
                arr[r * cols + c] = v;
                sum += v;
            }
            for (int c = 0; c < cols; c++) arr[r * cols + c] /= sum;
        }
        return arr;
    }

    private static void AssertCloseDouble(double[] expected, double[] actual, double tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol,
                $"Index {i}: expected {expected[i]}, actual {actual[i]}, diff {Math.Abs(expected[i] - actual[i])}");
        }
    }

    private static void AssertCloseFloat(float[] expected, float[] actual, float tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol,
                $"Index {i}: expected {expected[i]}, actual {actual[i]}, diff {Math.Abs(expected[i] - actual[i])}");
        }
    }

    internal interface IMockKdBackend : IDirectGpuBackend, IKnowledgeDistillationBackend, IFusedRowKernelBackend,
        ISparseDistillationTeacherGradientBackend
    {
    }

    internal sealed class MockKdTelemetry
    {
        public int FullFwdCalls;
        public int FullBwdCalls;
        public int SparseFwdCalls;
        public int SparseBwdCalls;
        public int SparseTeacherGradCalls;
        public int TempSoftmaxTopKCalls;
        public int AccumulateComponentCalls;
        public int DownloadCalls;
        public int LogSoftmaxCeFwdCalls;
        public int LogSoftmaxCeBwdCalls;
        public bool ObservedBackwardAddTrue;
        public List<IntPtr> RowStatsHandles { get; } = new();
        public List<IntPtr> LogSoftmaxCeRowMaxHandles { get; } = new();
    }

    private sealed class MockKdGpuFixture : IDisposable
    {
        private readonly DirectGpuEngine _direct;
        public MockKdTelemetry State { get; } = new();
        public IMockKdBackend Backend { get; }
        public DirectGpuTensorEngine Engine { get; }

        public MockKdGpuFixture()
        {
            var inner = MockDirectGpuBackend.Create(new MockBackendState());
            Backend = MockKdGpuBackendProxy.Wrap(inner, State);
            _direct = new DirectGpuEngine(Backend);
            Engine = new DirectGpuTensorEngine(_direct);
        }

        public void Dispose()
        {
            Engine.Dispose();
            _direct.Dispose();
        }
    }

    internal class MockKdGpuBackendProxy : DispatchProxy
    {
        private IDirectGpuBackend? _inner;
        private MockKdTelemetry? _telemetry;

        public static IMockKdBackend Wrap(IDirectGpuBackend inner, MockKdTelemetry telemetry)
        {
            var proxy = Create<IMockKdBackend, MockKdGpuBackendProxy>();
            var impl = (MockKdGpuBackendProxy)(object)proxy;
            impl._inner = inner;
            impl._telemetry = telemetry;
            return proxy;
        }

        private static MockGpuBuffer Buf(object? arg)
            => arg as MockGpuBuffer ?? throw new ArgumentException("Expected MockGpuBuffer.");

        private static int[] ReadInt32(MockGpuBuffer buf, int count)
        {
            var dst = new int[count];
            Buffer.BlockCopy(buf.Data, 0, dst, 0, count * sizeof(int));
            return dst;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod is null || _inner is null || _telemetry is null)
                throw new InvalidOperationException("Proxy not initialized.");
            var callArgs = args ?? Array.Empty<object?>();
            if (targetMethod.Name is nameof(IDirectGpuBackend.DownloadBuffer) or nameof(IDirectGpuBackend.DownloadByteBuffer))
                _telemetry.DownloadCalls++;

            switch (targetMethod.Name)
            {
                case "get_AccumulatesComponentsInForward":
                    return false;
                case nameof(IDirectGpuBackend.AllocateByteBuffer):
                {
                    int byteCount = Convert.ToInt32(callArgs[0]);
                    int floatLen = Math.Max(1, (byteCount + 3) / 4);
                    return new MockGpuBuffer(new float[floatLen]);
                }
                case "UploadToByteBuffer":
                {
                    var src = (byte[])(callArgs[0] ?? Array.Empty<byte>());
                    var dst = Buf(callArgs[1]);
                    Buffer.BlockCopy(src, 0, dst.Data, 0, Math.Min(src.Length, dst.Data.Length * sizeof(float)));
                    return null;
                }
                case "DownloadByteBuffer":
                {
                    var src = Buf(callArgs[0]);
                    if (callArgs.Length == 1)
                    {
                        var bytes = new byte[src.Data.Length * sizeof(float)];
                        Buffer.BlockCopy(src.Data, 0, bytes, 0, bytes.Length);
                        return bytes;
                    }
                    var dst = (byte[])(callArgs[1] ?? Array.Empty<byte>());
                    Buffer.BlockCopy(src.Data, 0, dst, 0, Math.Min(dst.Length, src.Data.Length * sizeof(float)));
                    return null;
                }
                case "LogSoftmax":
                {
                    var x = Buf(callArgs[0]).Data;
                    var y = Buf(callArgs[1]).Data;
                    int rows = Convert.ToInt32(callArgs[2]);
                    int cols = Convert.ToInt32(callArgs[3]);
                    for (int r = 0; r < rows; r++)
                    {
                        int off = r * cols;
                        double m = double.NegativeInfinity;
                        for (int c = 0; c < cols; c++) m = Math.Max(m, x[off + c]);
                        double s = 0.0;
                        for (int c = 0; c < cols; c++) s += Math.Exp(x[off + c] - m);
                        double lse = m + Math.Log(s);
                        for (int c = 0; c < cols; c++) y[off + c] = (float)(x[off + c] - lse);
                    }
                    return null;
                }
                case "DivideScalar":
                {
                    var a = Buf(callArgs[0]).Data;
                    var o = Buf(callArgs[1]).Data;
                    float div = Convert.ToSingle(callArgs[2]);
                    int n = Convert.ToInt32(callArgs[3]);
                    for (int i = 0; i < n; i++) o[i] = a[i] / div;
                    return null;
                }
                case nameof(IDirectGpuBackend.Sum):
                {
                    var a = Buf(callArgs[0]).Data;
                    int n = Convert.ToInt32(callArgs[1]);
                    double s = 0.0;
                    for (int i = 0; i < n; i++) s += a[i];
                    return (float)s;
                }
                case "CopyBuffer":
                {
                    var src = Buf(callArgs[0]).Data;
                    var dst = Buf(callArgs[1]).Data;
                    int n = Convert.ToInt32(callArgs[2]);
                    Array.Copy(src, 0, dst, 0, n);
                    return null;
                }
                case "MaxAxis":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    int outerSize = Convert.ToInt32(callArgs[2]);
                    int reduceSize = Convert.ToInt32(callArgs[3]);
                    for (int o = 0; o < outerSize; o++)
                    {
                        float m = float.NegativeInfinity;
                        int baseOff = o * reduceSize;
                        for (int r = 0; r < reduceSize; r++)
                        {
                            float v = a[baseOff + r];
                            if (float.IsNaN(v)) { m = float.NaN; break; }
                            if (v > m) m = v;
                        }
                        b[o] = m;
                    }
                    return null;
                }
                case "Subtract":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    var c = Buf(callArgs[2]).Data;
                    int n = Convert.ToInt32(callArgs[3]);
                    for (int i = 0; i < n; i++) c[i] = a[i] - b[i];
                    return null;
                }
                case "Exp":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    int n = Convert.ToInt32(callArgs[2]);
                    for (int i = 0; i < n; i++) b[i] = (float)Math.Exp(a[i]);
                    return null;
                }
                case "Log":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    int n = Convert.ToInt32(callArgs[2]);
                    for (int i = 0; i < n; i++) b[i] = (float)Math.Log(a[i]);
                    return null;
                }
                case "GreaterThan":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    var c = Buf(callArgs[2]).Data;
                    int n = Convert.ToInt32(callArgs[3]);
                    for (int i = 0; i < n; i++) c[i] = a[i] > b[i] ? 1f : 0f;
                    return null;
                }
                case "Gather":
                {
                    var src = Buf(callArgs[0]).Data;
                    var idx = ReadInt32(Buf(callArgs[1]), Convert.ToInt32(callArgs[3]));
                    var dst = Buf(callArgs[2]).Data;
                    int numIdx = Convert.ToInt32(callArgs[3]);
                    int feat = Convert.ToInt32(callArgs[4]);
                    for (int i = 0; i < numIdx; i++)
                    {
                        Array.Copy(src, idx[i] * feat, dst, i * feat, feat);
                    }
                    return null;
                }
                case "BroadcastMultiplyFirstAxis":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    var c = Buf(callArgs[2]).Data;
                    int outer = Convert.ToInt32(callArgs[3]);
                    int inner = Convert.ToInt32(callArgs[4]);
                    for (int o = 0; o < outer; o++)
                        for (int r = 0; r < inner; r++)
                            c[o * inner + r] = a[o * inner + r] * b[o];
                    return null;
                }
                case "BroadcastMultiplyLastAxis":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    var c = Buf(callArgs[2]).Data;
                    int outer = Convert.ToInt32(callArgs[3]);
                    int inner = Convert.ToInt32(callArgs[4]);
                    for (int o = 0; o < outer; o++)
                        for (int r = 0; r < inner; r++)
                            c[o * inner + r] = a[o * inner + r] * b[r];
                    return null;
                }
                case "SumAxis":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    int outerSize = Convert.ToInt32(callArgs[2]);
                    int reduceSize = Convert.ToInt32(callArgs[3]);
                    for (int o = 0; o < outerSize; o++)
                    {
                        double s = 0.0;
                        int baseOff = o * reduceSize;
                        for (int r = 0; r < reduceSize; r++) s += a[baseOff + r];
                        b[o] = (float)s;
                    }
                    return null;
                }
                case "Scale":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    float scalar = Convert.ToSingle(callArgs[2]);
                    int n = Convert.ToInt32(callArgs[3]);
                    for (int i = 0; i < n; i++) b[i] = a[i] * scalar;
                    return null;
                }
                case "Negate":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    int n = Convert.ToInt32(callArgs[2]);
                    for (int i = 0; i < n; i++) b[i] = -a[i];
                    return null;
                }
                case "Multiply":
                {
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    var c = Buf(callArgs[2]).Data;
                    int n = Convert.ToInt32(callArgs[3]);
                    for (int i = 0; i < n; i++) c[i] = a[i] * b[i];
                    return null;
                }
                case "Gemm":
                {
                    // DirectGpuEngine capability warmup runs a tiny 1x1 or MxN=KxN Gemm probe on construction.
                    var a = Buf(callArgs[0]).Data;
                    var b = Buf(callArgs[1]).Data;
                    var c = Buf(callArgs[2]).Data;
                    int m = Convert.ToInt32(callArgs[3]);
                    int n = Convert.ToInt32(callArgs[4]);
                    int k = Convert.ToInt32(callArgs[5]);
                    float alpha = Convert.ToSingle(callArgs[6]);
                    float beta = Convert.ToSingle(callArgs[7]);
                    for (int i = 0; i < m; i++)
                    {
                        for (int j = 0; j < n; j++)
                        {
                            double sum = 0.0;
                            for (int p = 0; p < k; p++) sum += a[i * k + p] * b[p * n + j];
                            c[i * n + j] = (float)(alpha * sum + (beta == 0f ? 0.0 : beta * c[i * n + j]));
                        }
                    }
                    return null;
                }
                case nameof(IKnowledgeDistillationBackend.TryDistillationLossForward):
                    return ExecuteFullFwd(callArgs);
                case nameof(IKnowledgeDistillationBackend.TryDistillationLossBackward):
                    return ExecuteFullBwd(callArgs);
                case nameof(IKnowledgeDistillationBackend.TrySparseTopKDistillationLossForward):
                    return ExecuteSparseFwd(callArgs);
                case nameof(IKnowledgeDistillationBackend.TrySparseTopKDistillationLossBackward):
                    return ExecuteSparseBwd(callArgs);
                case nameof(ISparseDistillationTeacherGradientBackend.TrySparseTopKDistillationTeacherGradient):
                    return ExecuteSparseTeacherGrad(callArgs);
                case nameof(IKnowledgeDistillationBackend.TryTemperatureSoftmaxTopK):
                    return ExecuteTempTopK(callArgs);
                case nameof(IKnowledgeDistillationBackend.TryAccumulateDistillationComponents):
                    return ExecuteAccumulateComponents(callArgs);
                case nameof(IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyForward):
                    return ExecuteLogSoftmaxCeFwd(callArgs);
                case nameof(IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyBackward):
                    return ExecuteLogSoftmaxCeBwd(callArgs);
            }

            if (targetMethod.DeclaringType == typeof(IFusedRowKernelBackend))
                return false;

            return targetMethod.Invoke(_inner, callArgs);
        }

        private bool ExecuteFullFwd(object?[] args)
        {
            if (_telemetry is null) return false;
            _telemetry.FullFwdCalls++;
            var s = Buf(args[0]).Data;
            var t = Buf(args[1]).Data;
            var dense = args[2] is MockGpuBuffer db ? db.Data.Select(v => (double)v).ToArray() : null;
            var idx = args[3] is MockGpuBuffer ib ? ReadInt32(ib, Convert.ToInt32(args[6])) : null;
            var stats = Buf(args[4]);
            _telemetry.RowStatsHandles.Add(stats.Handle);
            var lossOut = Buf(args[5]).Data;
            int rows = Convert.ToInt32(args[6]);
            int cols = Convert.ToInt32(args[7]);
            float temp = Convert.ToSingle(args[8]);
            float alpha = Convert.ToSingle(args[9]);

            var (loss, _, _, _) = ReferenceFullDistillation(
                s.Take(rows * cols).Select(v => (double)v).ToArray(),
                t.Take(rows * cols).Select(v => (double)v).ToArray(),
                dense, idx, rows, cols, temp, alpha);

            for (int r = 0; r < rows; r++)
            {
                int off = r * cols;
                double invT = 1.0 / temp;
                double mS1 = double.NegativeInfinity, mT1 = double.NegativeInfinity;
                for (int c = 0; c < cols; c++)
                {
                    mS1 = Math.Max(mS1, s[off + c]);
                    mT1 = Math.Max(mT1, t[off + c]);
                }
                double sST = 0, sTT = 0, sS1 = 0;
                for (int c = 0; c < cols; c++)
                {
                    sST += Math.Exp((s[off + c] - mS1) * invT);
                    sTT += Math.Exp((t[off + c] - mT1) * invT);
                    sS1 += Math.Exp(s[off + c] - mS1);
                }
                int st = r * KnowledgeDistillationKernelLimits.FullRowStatsStride;
                stats.Data[st] = (float)mS1;
                stats.Data[st + 1] = (float)Math.Log(sST);
                stats.Data[st + 2] = (float)mT1;
                stats.Data[st + 3] = (float)Math.Log(sTT);
                stats.Data[st + 4] = (float)Math.Log(sS1);
                stats.Data[st + 5] = (float)loss;
            }
            lossOut[0] = (float)loss;
            int componentOffset = Convert.ToInt32(args[10]);
            if (componentOffset > 0)
            {
                var comps = ReferenceFullComponents(
                    s.Take(rows * cols).Select(v => (double)v).ToArray(),
                    t.Take(rows * cols).Select(v => (double)v).ToArray(),
                    dense?.Take(rows * cols).ToArray(), idx, rows, cols, temp, alpha);
                for (int i = 0; i < comps.Length; i++) stats.Data[componentOffset + i] = (float)comps[i];
            }
            return true;
        }

        private bool ExecuteAccumulateComponents(object?[] args)
        {
            if (_telemetry is null) return false;
            _telemetry.AccumulateComponentCalls++;
            var stats = Buf(args[0]).Data;
            int componentOffset = Convert.ToInt32(args[1]);
            int rows = Convert.ToInt32(args[2]);
            var acc = Buf(args[3]).Data;
            for (int r = 0; r < rows; r++)
                for (int i = 0; i < KnowledgeDistillationKernelLimits.ComponentStride; i++)
                    acc[i] += stats[componentOffset + r * KnowledgeDistillationKernelLimits.ComponentStride + i];
            return true;
        }

        private bool ExecuteFullBwd(object?[] args)
        {
            if (_telemetry is null) return false;
            _telemetry.FullBwdCalls++;
            var s = Buf(args[0]).Data;
            var t = Buf(args[1]).Data;
            int rows = Convert.ToInt32(args[7]);
            int cols = Convert.ToInt32(args[8]);
            var dense = args[2] is MockGpuBuffer db ? db.Data.Take(rows * cols).Select(v => (double)v).ToArray() : null;
            var idx = args[3] is MockGpuBuffer ib ? ReadInt32(ib, rows) : null;
            float upstream = Buf(args[5]).Data[0];
            var dst = Buf(args[6]).Data;
            float temp = Convert.ToSingle(args[9]);
            float alpha = Convert.ToSingle(args[10]);
            bool add = Convert.ToBoolean(args[11]);
            if (add) _telemetry.ObservedBackwardAddTrue = true;

            var (_, gradS, _, _) = ReferenceFullDistillation(
                s.Take(rows * cols).Select(v => (double)v).ToArray(),
                t.Take(rows * cols).Select(v => (double)v).ToArray(),
                dense, idx, rows, cols, temp, alpha);

            for (int i = 0; i < rows * cols; i++)
            {
                float g = (float)(gradS[i] * upstream);
                if (add) dst[i] += g;
                else dst[i] = g;
            }
            return true;
        }

        private bool ExecuteSparseFwd(object?[] args)
        {
            if (_telemetry is null) return false;
            _telemetry.SparseFwdCalls++;
            var s = Buf(args[0]).Data;
            var q = Buf(args[1]).Data;
            int rows = Convert.ToInt32(args[7]);
            int cols = Convert.ToInt32(args[8]);
            int k = Convert.ToInt32(args[9]);
            var topIdx = ReadInt32(Buf(args[2]), rows * k);
            var dense = args[3] is MockGpuBuffer db ? db.Data.Take(rows * cols).Select(v => (double)v).ToArray() : null;
            var tgtIdx = args[4] is MockGpuBuffer ib ? ReadInt32(ib, rows) : null;
            var lossOut = Buf(args[6]).Data;
            float temp = Convert.ToSingle(args[10]);
            float alpha = Convert.ToSingle(args[11]);

            var (loss, _, _) = ReferenceSparseTopKTailDistillation(
                s.Take(rows * cols).Select(v => (double)v).ToArray(),
                q.Take(rows * k).Select(v => (double)v).ToArray(),
                topIdx, dense, tgtIdx, rows, cols, k, temp, alpha);
            lossOut[0] = (float)loss;
            int componentOffset = Convert.ToInt32(args[12]);
            if (componentOffset > 0)
            {
                var stats = Buf(args[5]).Data;
                var comps = ReferenceSparseComponents(
                    s.Take(rows * cols).Select(v => (double)v).ToArray(),
                    q.Take(rows * k).Select(v => (double)v).ToArray(),
                    topIdx, dense, tgtIdx, rows, cols, k, temp, alpha);
                for (int i = 0; i < comps.Length; i++) stats[componentOffset + i] = (float)comps[i];
            }
            return true;
        }

        private bool ExecuteSparseBwd(object?[] args)
        {
            if (_telemetry is null) return false;
            _telemetry.SparseBwdCalls++;
            var s = Buf(args[0]).Data;
            var q = Buf(args[1]).Data;
            int rows = Convert.ToInt32(args[8]);
            int cols = Convert.ToInt32(args[9]);
            int k = Convert.ToInt32(args[10]);
            var topIdx = ReadInt32(Buf(args[2]), rows * k);
            var dense = args[3] is MockGpuBuffer db ? db.Data.Take(rows * cols).Select(v => (double)v).ToArray() : null;
            var tgtIdx = args[4] is MockGpuBuffer ib ? ReadInt32(ib, rows) : null;
            float upstream = Buf(args[6]).Data[0];
            var dst = Buf(args[7]).Data;
            float temp = Convert.ToSingle(args[11]);
            float alpha = Convert.ToSingle(args[12]);
            bool add = Convert.ToBoolean(args[13]);
            if (add) _telemetry.ObservedBackwardAddTrue = true;

            var (_, gradS, _) = ReferenceSparseTopKTailDistillation(
                s.Take(rows * cols).Select(v => (double)v).ToArray(),
                q.Take(rows * k).Select(v => (double)v).ToArray(),
                topIdx, dense, tgtIdx, rows, cols, k, temp, alpha);

            for (int i = 0; i < rows * cols; i++)
            {
                float g = (float)(gradS[i] * upstream);
                if (add) dst[i] += g;
                else dst[i] = g;
            }
            return true;
        }

        // The gradient of the mean sparse Top-K + tail KL with respect to the teacher's top-K probabilities, from the
        // logits (the mock's forward keeps no row statistics): per slot T²·w·(log q + 1 − log p_j) − T²·w·(log q_tail + 1 −
        // log p_tail) over rows, with p the student's temperature softmax and p_tail its mass off the top-K ids.
        private bool ExecuteSparseTeacherGrad(object?[] args)
        {
            if (_telemetry is null) return false;
            _telemetry.SparseTeacherGradCalls++;
            var s = Buf(args[0]).Data;
            var q = Buf(args[1]).Data;
            int rows = Convert.ToInt32(args[6]);
            int cols = Convert.ToInt32(args[7]);
            int k = Convert.ToInt32(args[8]);
            var topIdx = ReadInt32(Buf(args[2]), rows * k);
            float upstream = Buf(args[4]).Data[0];
            var dst = Buf(args[5]).Data;
            double temp = Convert.ToSingle(args[9]);
            double softWeight = Convert.ToSingle(args[10]);
            bool add = Convert.ToBoolean(args[11]);
            double scale = upstream / (double)rows * softWeight * temp * temp;
            for (int r = 0; r < rows; r++)
            {
                double max = double.NegativeInfinity;
                for (int c = 0; c < cols; c++) max = Math.Max(max, s[r * cols + c]);
                double sum = 0.0;
                for (int c = 0; c < cols; c++) sum += Math.Exp((s[r * cols + c] - max) / temp);
                double logSum = Math.Log(sum);
                var isTop = new bool[cols];
                double mass = 0.0;
                for (int j = 0; j < k; j++)
                {
                    int id = topIdx[r * k + j];
                    if (id >= 0 && id < cols) isTop[id] = true;
                    mass += q[r * k + j];
                }
                double tailTerm = 0.0;
                double qTail = Math.Max(0.0, 1.0 - mass);
                if (k < cols && mass < 1.0 && qTail > 0.0)
                {
                    double tailSum = 0.0;
                    for (int c = 0; c < cols; c++)
                        if (!isTop[c]) tailSum += Math.Exp((s[r * cols + c] - max) / temp);
                    tailTerm = Math.Log(qTail) + 1.0 - (Math.Log(tailSum) - logSum);
                }
                for (int j = 0; j < k; j++)
                {
                    double qj = q[r * k + j];
                    int id = topIdx[r * k + j];
                    double top = qj > 0.0 && id >= 0 && id < cols
                        ? Math.Log(qj) + 1.0 - ((s[r * cols + id] - max) / temp - logSum)
                        : 0.0;
                    float g = (float)(scale * (top - tailTerm));
                    if (add) dst[r * k + j] += g;
                    else dst[r * k + j] = g;
                }
            }
            return true;
        }

        private bool ExecuteTempTopK(object?[] args)
        {
            if (_telemetry is null) return false;
            _telemetry.TempSoftmaxTopKCalls++;
            var logits = Buf(args[0]).Data;
            var topProbs = Buf(args[1]).Data;
            var topIndicesBuf = Buf(args[2]);
            int rows = Convert.ToInt32(args[3]);
            int cols = Convert.ToInt32(args[4]);
            int k = Convert.ToInt32(args[5]);
            float temp = Convert.ToSingle(args[6]);

            var cpu = new CpuEngine();
            var (tp, ti) = cpu.TensorTemperatureSoftmaxTopK(
                new Tensor<float>(logits.Take(rows * cols).ToArray(), new[] { rows, cols }), temp, k);
            Array.Copy(tp.GetDataArray(), topProbs, rows * k);
            Buffer.BlockCopy(ti.GetDataArray(), 0, topIndicesBuf.Data, 0, rows * k * sizeof(int));
            return true;
        }

        private bool ExecuteLogSoftmaxCeFwd(object?[] args)
        {
            if (_telemetry is null) return false;
            _telemetry.LogSoftmaxCeFwdCalls++;
            var logits = Buf(args[0]).Data;
            var targets = Buf(args[1]).Data;
            var rowMaxBuf = Buf(args[2]);
            _telemetry.LogSoftmaxCeRowMaxHandles.Add(rowMaxBuf.Handle);
            var rowLse = Buf(args[3]).Data;
            var rowLosses = Buf(args[4]).Data;
            var rowActive = Buf(args[5]).Data;
            int rows = Convert.ToInt32(args[6]);
            int cols = Convert.ToInt32(args[7]);

            for (int r = 0; r < rows; r++)
            {
                int off = r * cols;
                float rmax = float.NegativeInfinity;
                float mass = 0f;
                for (int c = 0; c < cols; c++)
                {
                    if (logits[off + c] > rmax) rmax = logits[off + c];
                    mass += Math.Abs(targets[off + c]);
                }
                rowMaxBuf.Data[r] = rmax;
                double sumExp = 0.0;
                for (int c = 0; c < cols; c++)
                    sumExp += Math.Exp(logits[off + c] - rmax);
                float shiftedLse = (float)Math.Log(sumExp);
                rowLse[r] = shiftedLse;
                if (mass == 0f)
                {
                    rowLosses[r] = 0f;
                    rowActive[r] = 0f;
                }
                else
                {
                    double lossRow = 0.0;
                    for (int c = 0; c < cols; c++)
                    {
                        if (targets[off + c] != 0f)
                            lossRow -= targets[off + c] * ((logits[off + c] - rmax) - shiftedLse);
                    }
                    rowLosses[r] = (float)lossRow;
                    rowActive[r] = 1f;
                }
            }
            return true;
        }

        private bool ExecuteLogSoftmaxCeBwd(object?[] args)
        {
            if (_telemetry is null) return false;
            _telemetry.LogSoftmaxCeBwdCalls++;
            float gradOut = Buf(args[0]).Data[0];
            var logits = Buf(args[1]).Data;
            var targets = Buf(args[2]).Data;
            var rowMax = Buf(args[3]).Data;
            var rowLse = Buf(args[4]).Data;
            var gradLogits = Buf(args[5]).Data;
            int rows = Convert.ToInt32(args[6]);
            int cols = Convert.ToInt32(args[7]);
            float overallScale = Convert.ToSingle(args[8]);

            float scale = gradOut * overallScale;
            for (int r = 0; r < rows; r++)
            {
                int off = r * cols;
                double targetSum = 0.0;
                double rowMass = 0.0;
                for (int c = 0; c < cols; c++)
                {
                    targetSum += targets[off + c];
                    rowMass += Math.Abs(targets[off + c]);
                }
                if (rowMass == 0.0)
                {
                    for (int c = 0; c < cols; c++) gradLogits[off + c] = 0f;
                }
                else
                {
                    float rmax = rowMax[r];
                    float shiftedLse = rowLse[r];
                    for (int c = 0; c < cols; c++)
                    {
                        double prob = Math.Exp((logits[off + c] - rmax) - shiftedLse);
                        gradLogits[off + c] = (float)(scale * (targetSum * prob - targets[off + c]));
                    }
                }
            }
            return true;
        }
    }
}
