using System.Buffers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    public virtual Tensor<T> LstmCellFromGates<T>(Tensor<T> gates, Tensor<T> previousCell, out Tensor<T> cell)
    {
        if (gates is null) throw new ArgumentNullException(nameof(gates));
        if (previousCell is null) throw new ArgumentNullException(nameof(previousCell));
        if (previousCell.Rank < 1 || gates.Rank != previousCell.Rank)
            throw new ArgumentException("Gates and cell must have matching nonzero ranks.");
        int hidden = previousCell.Shape[previousCell.Rank - 1];
        for (int d = 0; d < gates.Rank; d++)
            if (gates.Shape[d] != (d == gates.Rank - 1 ? checked(4 * hidden) : previousCell.Shape[d]))
                throw new ArgumentException("Gates must match the cell shape with four times the last dimension.", nameof(gates));
        if (hidden == 0) throw new ArgumentException("Cell width must be positive.", nameof(previousCell));
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
        {
            Tensor<T> Gate(int i) => TensorNarrow(gates, gates.Rank - 1, i * hidden, hidden);
            cell = TensorAdd(TensorMultiply(Sigmoid(Gate(1)), previousCell), TensorMultiply(Sigmoid(Gate(0)), Tanh(Gate(2))));
            return TensorMultiply(Sigmoid(Gate(3)), Tanh(cell));
        }
        int count = previousCell.Length;
        Tensor<T> packet;
        if (GraphMode.IsActive && GraphMode.Current is { } scope && scope.BindEngine(this))
            packet = scope.RecordVariadic(LazyNodeType.Custom, "LstmCellFromGates", new[] { gates, previousCell },
                new[] { checked(2 * count) },
                (e, output) => DirectGpuTensorEngine.CopyResultInto(e, e.Cast<CpuEngine>().RunLstmGatePacket(gates, previousCell), output),
                LstmGateBackward<T>, null);
        else
        {
            GradientTape<T>.Current?.BindEngineIfUnset(this);
            packet = RunLstmGatePacket(gates, previousCell);
            if (DifferentiableOps.IsRecording<T>())
                DifferentiableOps.RecordIfActive("LstmCellFromGates", packet, new[] { gates, previousCell }, LstmGateBackward<T>, null);
        }
        cell = Reshape(TensorNarrow(packet, 0, count, count), previousCell.Shape.ToArray());
        return Reshape(TensorNarrow(packet, 0, 0, count), previousCell.Shape.ToArray());
    }

    private static double LstmGateSigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

    protected virtual Tensor<T> RunLstmGatePacket<T>(Tensor<T> gates, Tensor<T> previousCell)
    {
        if (typeof(T) == typeof(float))
            return (Tensor<T>)(object)RunLstmGatePacketFloat((Tensor<float>)(object)gates, (Tensor<float>)(object)previousCell);
        var ops = MathHelper.GetNumericOperations<T>();
        int count = previousCell.Length, hidden = previousCell.Shape[previousCell.Rank - 1];
        var pre = ReadOnlyKernelArray.Of(gates.ReadFlattened()); var old = ReadOnlyKernelArray.Of(previousCell.ReadFlattened());
        var result = new Tensor<T>(new[] { checked(2 * count) });
        using var write = result.LeaseWritable();
        for (int k = 0; k < count; k++)
        {
            int g = (k / hidden) * 4 * hidden + k % hidden;
            double i = LstmGateSigmoid(ops.ToDouble(pre[g]));
            double f = LstmGateSigmoid(ops.ToDouble(pre[g + hidden]));
            double z = Math.Tanh(ops.ToDouble(pre[g + 2 * hidden]));
            double o = LstmGateSigmoid(ops.ToDouble(pre[g + 3 * hidden]));
            double c = f * ops.ToDouble(old[k]) + i * z;
            write.Span[k] = ops.FromDouble(o * Math.Tanh(c));
            write.Span[count + k] = ops.FromDouble(c);
        }
        return result;
    }

    private static void LstmGateBackward<T>(Tensor<T> gradient, Tensor<T>[] inputs, Tensor<T> output,
        object[]? saved, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        // Under create-graph: differentiate the packet [h, c] written with the recorded gate ops (the decomposed form
        // the non-float element types run), so the gradient stays a node of the graph.
        if (BackwardFunctions<T>.CreatesGraph && LstmGateBackwardCreateGraph(gradient, inputs, engine, grads))
            return;
        if (engine.TryGet<DirectGpuTensorEngine>(out var gpu) && gpu.TryLstmGateBackward(gradient, inputs, output, grads)) return;
        if (typeof(T) == typeof(float))
        {
            var (dgFloat, dcFloat) = LstmGateBackwardFloat((Tensor<float>)(object)gradient,
                (Tensor<float>)(object)inputs[0], (Tensor<float>)(object)inputs[1], (Tensor<float>)(object)output);
            if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], (Tensor<T>)(object)dgFloat, engine);
            if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], (Tensor<T>)(object)dcFloat, engine);
            return;
        }
        var ops = MathHelper.GetNumericOperations<T>();
        int count = inputs[1].Length, hidden = inputs[1].Shape[inputs[1].Rank - 1];
        var pre = ReadOnlyKernelArray.Of(inputs[0].ReadFlattened()); var old = ReadOnlyKernelArray.Of(inputs[1].ReadFlattened());
        var dy = ReadOnlyKernelArray.Of(gradient.ReadFlattened()); var y = ReadOnlyKernelArray.Of(output.ReadFlattened());
        var dg = new Tensor<T>(inputs[0].Shape.ToArray()); var dc = new Tensor<T>(inputs[1].Shape.ToArray());
        using (var gw = dg.LeaseWritable())
        using (var cw = dc.LeaseWritable())
        for (int k = 0; k < count; k++)
        {
            int g = (k / hidden) * 4 * hidden + k % hidden;
            double i = LstmGateSigmoid(ops.ToDouble(pre[g]));
            double f = LstmGateSigmoid(ops.ToDouble(pre[g + hidden]));
            double z = Math.Tanh(ops.ToDouble(pre[g + 2 * hidden]));
            double o = LstmGateSigmoid(ops.ToDouble(pre[g + 3 * hidden]));
            double tc = Math.Tanh(ops.ToDouble(y[count + k])), dh = ops.ToDouble(dy[k]);
            double d = ops.ToDouble(dy[count + k]) + dh * o * (1 - tc * tc);
            gw.Span[g] = ops.FromDouble(d * z * i * (1 - i));
            gw.Span[g + hidden] = ops.FromDouble(d * ops.ToDouble(old[k]) * f * (1 - f));
            gw.Span[g + 2 * hidden] = ops.FromDouble(d * i * (1 - z * z));
            gw.Span[g + 3 * hidden] = ops.FromDouble(dh * tc * o * (1 - o));
            cw.Span[k] = ops.FromDouble(d * f);
        }
        if (DifferentiableOps.IsGradientRequired(inputs[0])) DifferentiableOps.AccumulateGrad(grads, inputs[0], dg, engine);
        if (DifferentiableOps.IsGradientRequired(inputs[1])) DifferentiableOps.AccumulateGrad(grads, inputs[1], dc, engine);
    }

    // The create-graph path of LstmGateBackward, kept out of it so its first-order path allocates no closure.
    private static bool LstmGateBackwardCreateGraph<T>(Tensor<T> gradient, Tensor<T>[] inputs, IEngine engine,
        Dictionary<Tensor<T>, Tensor<T>> grads)
        => BackwardFunctions<T>.TryCompositeBackward(gradient, inputs, engine, grads, e =>
            {
                var gates = inputs[0];
                var previousCell = inputs[1];
                int hidden = previousCell.Shape[previousCell.Rank - 1];
                Tensor<T> Gate(int i) => e.TensorNarrow(gates, gates.Rank - 1, i * hidden, hidden);
                var c = e.TensorAdd(e.TensorMultiply(e.TensorSigmoid(Gate(1)), previousCell),
                    e.TensorMultiply(e.TensorSigmoid(Gate(0)), e.Tanh(Gate(2))));
                var h = e.TensorMultiply(e.TensorSigmoid(Gate(3)), e.Tanh(c));
                int count = previousCell.Length;
                return e.Concat(new[] { e.Reshape(h, new[] { count }), e.Reshape(c, new[] { count }) }, 0);
            });

    private static float[] ActivateLstmGatesFloat(Tensor<float> gates, int hidden)
    {
        int total = gates.Length;
        if (total == 0) return Array.Empty<float>();
        var pre = gates.ReadFlattened().Span;
        var activated = ArrayPool<float>.Shared.Rent(total);
        int count = total / 4;
        // Gate-major scratch lets each activation process one long SIMD span instead
        // of restarting its dispatch and vector tail for every spatial position.
        for (int row = 0; row < count / hidden; row++)
            for (int gate = 0; gate < 4; gate++)
                pre.Slice(row * 4 * hidden + gate * hidden, hidden)
                    .CopyTo(activated.AsSpan(gate * count + row * hidden, hidden));
        Simd.SimdKernels.Sigmoid(activated.AsSpan(0, count), activated.AsSpan(0, count));
        Simd.SimdKernels.Sigmoid(activated.AsSpan(count, count), activated.AsSpan(count, count));
        Simd.SimdKernels.Tanh(activated.AsSpan(2 * count, count), activated.AsSpan(2 * count, count));
        Simd.SimdKernels.Sigmoid(activated.AsSpan(3 * count, count), activated.AsSpan(3 * count, count));
        return activated;
    }

    private static Tensor<float> RunLstmGatePacketFloat(Tensor<float> gates, Tensor<float> previousCell)
    {
        int count = previousCell.Length, hidden = previousCell.Shape[previousCell.Rank - 1];
        var act = ActivateLstmGatesFloat(gates, hidden);
        try
        {
            var old = ReadOnlyKernelArray.Of(previousCell.ReadFlattened());
            var result = new Tensor<float>(new[] { checked(2 * count) });
            using var write = result.LeaseWritable();
            var cell = write.Span.Slice(count, count); var hiddenOut = write.Span.Slice(0, count);
            int position = 0;
#if NET5_0_OR_GREATER
            if (System.Numerics.Vector.IsHardwareAccelerated)
            {
                int width = System.Numerics.Vector<float>.Count;
                for (; position <= count - width; position += width)
                    (new System.Numerics.Vector<float>(act, count + position) * new System.Numerics.Vector<float>(old, position)
                        + new System.Numerics.Vector<float>(act, position) * new System.Numerics.Vector<float>(act, 2 * count + position))
                        .CopyTo(cell.Slice(position, width));
            }
#endif
            for (int k = position; k < count; k++)
            {
                cell[k] = act[count + k] * old[k] + act[k] * act[2 * count + k];
            }
            Simd.SimdKernels.Tanh(cell, hiddenOut);
            for (int k = 0; k < count; k++)
                hiddenOut[k] *= act[3 * count + k];
            return result;
        }
        finally
        {
            if (act.Length > 0) ArrayPool<float>.Shared.Return(act);
        }
    }

    private static (Tensor<float> gates, Tensor<float> cell) LstmGateBackwardFloat(
        Tensor<float> gradient, Tensor<float> gates, Tensor<float> previousCell, Tensor<float> output)
    {
        int count = previousCell.Length, hidden = previousCell.Shape[previousCell.Rank - 1];
        var act = ActivateLstmGatesFloat(gates, hidden);
        float[] tc = Array.Empty<float>();
        try
        {
            var old = ReadOnlyKernelArray.Of(previousCell.ReadFlattened());
            var dy = ReadOnlyKernelArray.Of(gradient.ReadFlattened()); var y = ReadOnlyKernelArray.Of(output.ReadFlattened());
            tc = count == 0 ? Array.Empty<float>() : ArrayPool<float>.Shared.Rent(count);
            Simd.SimdKernels.Tanh(y.AsSpan(count, count), tc.AsSpan(0, count));
            var dg = new Tensor<float>(gates.Shape.ToArray()); var dc = new Tensor<float>(previousCell.Shape.ToArray());
            using var gw = dg.LeaseWritable(); using var cw = dc.LeaseWritable();
            for (int row = 0; row < count / hidden; row++)
            {
                int column = 0;
#if NET5_0_OR_GREATER
                if (System.Numerics.Vector.IsHardwareAccelerated)
                {
                    int width = System.Numerics.Vector<float>.Count;
                    var one = System.Numerics.Vector<float>.One;
                    for (; column <= hidden - width; column += width)
                    {
                        int k = row * hidden + column, g = row * 4 * hidden + column;
                        var i = new System.Numerics.Vector<float>(act, k);
                        var f = new System.Numerics.Vector<float>(act, count + k);
                        var z = new System.Numerics.Vector<float>(act, 2 * count + k);
                        var o = new System.Numerics.Vector<float>(act, 3 * count + k);
                        var tanh = new System.Numerics.Vector<float>(tc, k);
                        var dh = new System.Numerics.Vector<float>(dy, k);
                        var d = new System.Numerics.Vector<float>(dy, count + k) + dh * o * (one - tanh * tanh);
                        (d * z * i * (one - i)).CopyTo(gw.Span.Slice(g, width));
                        (d * new System.Numerics.Vector<float>(old, k) * f * (one - f)).CopyTo(gw.Span.Slice(g + hidden, width));
                        (d * i * (one - z * z)).CopyTo(gw.Span.Slice(g + 2 * hidden, width));
                        (dh * tanh * o * (one - o)).CopyTo(gw.Span.Slice(g + 3 * hidden, width));
                        (d * f).CopyTo(cw.Span.Slice(k, width));
                    }
                }
#endif
                for (; column < hidden; column++)
                {
                    int k = row * hidden + column, g = row * 4 * hidden + column;
                    float i = act[k], f = act[count + k], z = act[2 * count + k], o = act[3 * count + k];
                    float d = dy[count + k] + dy[k] * o * (1 - tc[k] * tc[k]);
                    gw.Span[g] = d * z * i * (1 - i);
                    gw.Span[g + hidden] = d * old[k] * f * (1 - f);
                    gw.Span[g + 2 * hidden] = d * i * (1 - z * z);
                    gw.Span[g + 3 * hidden] = dy[k] * tc[k] * o * (1 - o);
                    cw.Span[k] = d * f;
                }
            }
            return (dg, dc);
        }
        finally
        {
            if (tc.Length > 0) ArrayPool<float>.Shared.Return(tc);
            if (act.Length > 0) ArrayPool<float>.Shared.Return(act);
        }
    }

}
