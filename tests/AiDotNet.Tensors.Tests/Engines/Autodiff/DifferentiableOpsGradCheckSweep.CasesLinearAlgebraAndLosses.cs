using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

/// <summary>Argument-table entries for the linear-algebra, recurrent-cell and box-loss ops.</summary>
public partial class DifferentiableOpsGradCheckSweep
{
    static partial void AddCasesLinearAlgebraAndLosses(Dictionary<string, Func<Random, object[]>> cases)
    {
        // input + alpha·Σ_b batch1[b]·batch2[b] (addbmm) / per batch (baddbmm); beta and alpha off 1 so both scales are checked.
        cases["TensorAddbmm"] = r => [SafeTensor([2, 4], r), SafeTensor([3, 2, 3], r), SafeTensor([3, 3, 4], r), 0.7, 1.3];
        cases["TensorBaddbmm"] = r => [SafeTensor([3, 2, 4], r), SafeTensor([3, 2, 3], r), SafeTensor([3, 3, 4], r), 0.7, 1.3];
        cases["TensorAddmv"] = r => [SafeTensor([3], r), SafeTensor([3, 4], r), SafeTensor([4], r), 0.7, 1.3];
        cases["TensorBatchMatMul"] = r => [SafeTensor([2, 2, 3], r), SafeTensor([2, 3, 2], r)];
        // x1 [N, in1], x2 [N, in2], weight [out, in1, in2], bias [out].
        cases["TensorBilinear"] = r => [SafeTensor([2, 3], r), SafeTensor([2, 2], r), SafeTensor([4, 3, 2], r), SafeTensor([4], r)];

        // Boxes as (x1, y1, x2, y2) with x2 > x1, y2 > y1, overlapping but distinct, so every IoU term is smooth.
        cases["TensorIoULoss"] = r => [Boxes(3, r), Boxes(3, r)];
        cases["TensorGIoULoss"] = r => [Boxes(3, r), Boxes(3, r)];
        cases["TensorDIoULoss"] = r => [Boxes(3, r), Boxes(3, r)];
        cases["TensorCIoULoss"] = r => [Boxes(3, r), Boxes(3, r)];

        // The expert forward: rows [0, 2) use b[0], rows [2, 4) use b[1]; bias [N].
        cases["TensorGroupedMatMul"] = r => [SafeTensor([4, 3], r), SafeTensor([2, 3, 2], r),
            new Tensor<int>(new[] { 2, 4 }, new[] { 2 }), SafeTensor([2], r)];

        // Points (and the bias point) well inside the unit ball: ‖row‖ ≈ 0.2.
        cases["TensorHyperbolicLinear"] = r => [Scaled(SafeTensor([2, 3], r), 0.2), SafeTensor([4, 3], r),
            Scaled(SafeTensor([4], r), 0.1), 1.0];

        // PyTorch layouts: x [batch, in], h [batch, hidden], w_ih [gates·hidden, in], w_hh [gates·hidden, hidden].
        // The reflective default gave every tensor [2, 3], which is not a valid cell (hidden 3 against a 2-row w_hh).
        cases["TensorRnnCell"] = r => [SafeTensor([2, 3], r), SafeTensor([2, 4], r), SafeTensor([4, 3], r), SafeTensor([4, 4], r),
            SafeTensor([4], r), SafeTensor([4], r), RnnCellType.RnnTanh];
        cases["TensorGruCell"] = r => [SafeTensor([2, 3], r), SafeTensor([2, 4], r), SafeTensor([12, 3], r), SafeTensor([12, 4], r),
            SafeTensor([12], r), SafeTensor([12], r)];

        // Knowledge distillation fused ops: smooth probability targets and strictly interior Top-K mass
        // (sum_j q_j in [0.45, 0.60] so q_tail = 1 - sum_j q_j > 0.4 stays away from the 0 hinge under finite-diff probes).
        cases["TensorDistillationKlCrossEntropy"] = r => WrapNullableArgs(
            SafeTensor([3, 5], r),
            SafeTensor([3, 5], r),
            NormalizedProbRows(3, 5, r),
            null,
            2.0,
            0.35);
        cases["TensorSparseTopKTailDistillationLoss"] = r => WrapNullableArgs(
            SafeTensor([3, 6], r),
            InteriorTopKProbRows(3, 3, r),
            new Tensor<int>(new[] { 0, 2, 4, 1, 3, 5, 0, 4, 5 }, new[] { 3, 3 }),
            NormalizedProbRows(3, 6, r),
            null,
            2.0,
            0.35);
        // The loss-component overloads differentiate exactly like the plain forms; the trailing accumulator is an
        // output the loss never reads, so the gradient check sees the student gradient alone.
        cases["TensorDistillationKlCrossEntropy|T,T,T,Ti,double,double,T"] = r => WrapNullableArgs(
            SafeTensor([3, 5], r),
            SafeTensor([3, 5], r),
            NormalizedProbRows(3, 5, r),
            null,
            2.0,
            0.35,
            new Tensor<double>(new[] { DistillationLossComponents.Count }));
        cases["TensorSparseTopKTailDistillationLoss|T,T,Ti,T,Ti,double,double,T"] = r => WrapNullableArgs(
            SafeTensor([3, 6], r),
            InteriorTopKProbRows(3, 3, r),
            new Tensor<int>(new[] { 0, 2, 4, 1, 3, 5, 0, 4, 5 }, new[] { 3, 3 }),
            NormalizedProbRows(3, 6, r),
            null,
            2.0,
            0.35,
            new Tensor<double>(new[] { DistillationLossComponents.Count }));
        cases["TensorTemperatureSoftmaxTopK"] = r => [WellSeparatedRows(3, 6, r), 1.7, 3];
        // The fused readout + sparse loss: hidden [3, 4], weight [4, 6], bias [6], the same interior top-3 targets, hard
        // labels, T = 2, alpha = 0.35, the readout taking gradients.
        cases["FusedLinearSparseTopKTailDistillationLoss"] = r => WrapNullableArgs(
            SafeTensor([3, 4], r),
            SafeTensor([4, 6], r),
            SafeTensor([6], r),
            InteriorTopKProbRows(3, 3, r),
            new Tensor<int>(new[] { 0, 2, 4, 1, 3, 5, 0, 4, 5 }, new[] { 3, 3 }),
            new Tensor<int>(new[] { 1, 3, 5 }, new[] { 3 }),
            2.0,
            0.35,
            null,
            true);
    }

    private static object[] WrapNullableArgs(params object?[] items)
        => (object[])(object)items;

    private static Tensor<double> NormalizedProbRows(int rows, int cols, Random r)
    {
        var data = new double[rows * cols];
        for (int row = 0; row < rows; row++)
        {
            double sum = 0.0;
            for (int c = 0; c < cols; c++)
            {
                double v = 0.15 + 0.7 * r.NextDouble();
                data[row * cols + c] = v;
                sum += v;
            }
            for (int c = 0; c < cols; c++)
                data[row * cols + c] /= sum;
        }
        return new Tensor<double>(data, new[] { rows, cols });
    }

    private static Tensor<double> InteriorTopKProbRows(int rows, int k, Random r)
    {
        var data = new double[rows * k];
        for (int row = 0; row < rows; row++)
        {
            double targetMass = 0.45 + 0.15 * r.NextDouble();
            double sum = 0.0;
            for (int j = 0; j < k; j++)
            {
                double v = 0.2 + 0.6 * r.NextDouble();
                data[row * k + j] = v;
                sum += v;
            }
            for (int j = 0; j < k; j++)
                data[row * k + j] = data[row * k + j] / sum * targetMass;
        }
        return new Tensor<double>(data, new[] { rows, k });
    }

    private static Tensor<double> WellSeparatedRows(int rows, int cols, Random r)
    {
        var data = new double[rows * cols];
        for (int row = 0; row < rows; row++)
        {
            for (int c = 0; c < cols; c++)
            {
                int slot = (c * 5 + row * 2) % cols;
                data[row * cols + c] = -1.25 + 0.5 * slot + 0.04 * (r.NextDouble() - 0.5);
            }
        }
        return new Tensor<double>(data, new[] { rows, cols });
    }

    private static Tensor<double> Scaled(Tensor<double> t, double factor)
    {
        for (int i = 0; i < t.Length; i++) t[i] *= factor;
        return t;
    }
}
