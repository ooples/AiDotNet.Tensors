using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    private readonly AsyncLocal<CpuProductScope[]?> _cpuProductScopes = new();

    /// <summary>
    /// Selects the operand precision for float matmul, linear and Conv2D in this execution context.
    /// An eager product and a graph traced inside the scope round both operands to BF16 and accumulate
    /// in FP32. Each backward product also rounds its incoming gradient. Bias, reduction and optimizer
    /// arithmetic retain FP32. A graph keeps the precision in which it was traced on later replays.
    /// </summary>
    /// <param name="precision">BFloat16, or Float32 to suspend narrowing in a nested scope.</param>
    public IDisposable EnterCpuMatMulAutocast(PrecisionMode precision)
    {
        if (SupportsGpu)
            throw new NotSupportedException("CPU matmul autocast requires a CPU engine.");
        if (precision is not (PrecisionMode.BFloat16 or PrecisionMode.Float32))
            throw new NotSupportedException($"CPU matmul autocast supports BF16 and FP32, requested {precision}.");
        var scope = new CpuProductScope(this, precision);
        var previous = _cpuProductScopes.Value ?? Array.Empty<CpuProductScope>();
        var scopes = new CpuProductScope[previous.Length + 1];
        previous.CopyTo(scopes, 0);
        scopes[previous.Length] = scope;
        _cpuProductScopes.Value = scopes;
        return scope;
    }

    private sealed class CpuProductScope : IDisposable
    {
        private readonly CpuEngine _engine;
        internal readonly PrecisionMode Precision;

        internal CpuProductScope(CpuEngine engine, PrecisionMode precision)
        {
            _engine = engine;
            Precision = precision;
        }

        public void Dispose()
        {
            var scopes = _engine._cpuProductScopes.Value;
            if (scopes is null) return;
            int index = Array.IndexOf(scopes, this);
            if (index < 0) return;
            if (scopes.Length == 1)
            {
                _engine._cpuProductScopes.Value = null;
                return;
            }
            var remaining = new CpuProductScope[scopes.Length - 1];
            Array.Copy(scopes, remaining, index);
            Array.Copy(scopes, index + 1, remaining, index, remaining.Length - index);
            _engine._cpuProductScopes.Value = remaining;
        }
    }

    internal bool CpuBFloat16Products<T>() =>
        typeof(T) == typeof(float) && _cpuProductScopes.Value is { Length: > 0 } scopes
        && scopes[scopes.Length - 1].Precision == PrecisionMode.BFloat16
        && !GemmAutocastExemption.Active;

    private Tensor<T> BFloat16MatMul<T>(Tensor<T> a, Tensor<T> b, bool transposed)
    {
        using var inner = GemmAutocastExemption.Enter();
        var left = BFloat16Boundary(a, roundForward: true);
        var right = BFloat16Boundary(b, roundForward: true);
        var product = transposed ? TensorMatMulTransposed(left, right) : TensorMatMul(left, right);
        return BFloat16Boundary(product, roundForward: false);
    }

    private Tensor<T> BFloat16Conv2D<T>(Tensor<T> input, Tensor<T> kernel, int[] stride, int[] padding, int[] dilation)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (kernel is null) throw new ArgumentNullException(nameof(kernel));
        using var inner = GemmAutocastExemption.Enter();
        var product = Conv2D(BFloat16Boundary(input, roundForward: true), BFloat16Boundary(kernel, roundForward: true),
            stride, padding, dilation);
        return BFloat16Boundary(product, roundForward: false);
    }

    // Separate graph nodes keep the cast in every specialized compiled GEMM and convolution, including
    // their direct backward kernels. The product's output stays FP32; only dY entering its backward rounds.
    private Tensor<T> BFloat16Boundary<T>(Tensor<T> tensor, bool roundForward)
    {
        var source = CastTensorReference<float>(tensor);
        string name = roundForward ? "CpuBFloat16Operand" : "CpuBFloat16ProductGradient";
        BackwardFunction<float> backward = roundForward ? PassGradient : RoundGradient;
        Tensor<float> result;
        if (GraphMode.Current is { } graph)
        {
            graph.BindEngineIfUnset(this);
            result = graph.RecordUnary(LazyNodeType.Custom, name, source, source._shape,
                (engine, output) => CopyBFloat16Boundary(engine, source, output, roundForward), backward);
        }
        else
        {
            result = AutoTensorCache.RentOrAllocate<float>(source._shape);
            CopyBFloat16Boundary(this, source, result, roundForward);
            DifferentiableOps.RecordUnary(name, result, source, backward);
        }
        return CastTensorReference<T>(result);
    }

    private static void CopyBFloat16Boundary(IEngine engine, Tensor<float> input, Tensor<float> output, bool round)
    {
        // The destination is ordinary NCHW, including when a compiled convolution consumes it.
        if (input.Layout != LinearAlgebra.TensorLayout.Nchw) input = engine.ReorderToNchw(input);
        var destination = output.AsWritableSpan();
        if (!input.IsContiguous)
        {
            for (int i = 0; i < input.Length; i++)
            {
                float value = input.GetFlat(i);
                destination[i] = round ? BFloat16.ToFloat(BFloat16.FromFloat(value)) : value;
            }
            return;
        }
        var source = input.AsSpan();
        if (!round)
        {
            source.CopyTo(destination);
            return;
        }
        int offset = 0;
#if NET8_0_OR_GREATER
        if (System.Numerics.Vector.IsHardwareAccelerated)
        {
            var bits = System.Runtime.InteropServices.MemoryMarshal.Cast<float, uint>(source);
            var target = System.Runtime.InteropServices.MemoryMarshal.Cast<float, uint>(destination);
            var ones = new System.Numerics.Vector<uint>(1u);
            var bias = new System.Numerics.Vector<uint>(0x7fffu);
            var high = new System.Numerics.Vector<uint>(0xffff0000u);
            var magnitude = new System.Numerics.Vector<uint>(0x7fffffffu);
            var infinity = new System.Numerics.Vector<uint>(0x7f800000u);
            var quietNaN = new System.Numerics.Vector<uint>(0x00400000u);
            int width = System.Numerics.Vector<uint>.Count;
            for (; offset <= source.Length - width; offset += width)
            {
                var raw = new System.Numerics.Vector<uint>(bits.Slice(offset));
                var rounded = raw + bias + ((raw >> 16) & ones);
                var nan = System.Numerics.Vector.GreaterThan(raw & magnitude, infinity);
                (System.Numerics.Vector.ConditionalSelect(nan, raw | quietNaN, rounded) & high)
                    .CopyTo(target.Slice(offset));
            }
        }
#endif
        for (; offset < source.Length; offset++)
            destination[offset] = BFloat16.ToFloat(BFloat16.FromFloat(source[offset]));
    }

    private static void PassGradient(Tensor<float> grad, Tensor<float>[] inputs, Tensor<float> output,
        object[] saved, IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        if (!DifferentiableOps.IsGradientRequired(inputs[0])) return;
        if (inputs[0].Layout != LinearAlgebra.TensorLayout.Nchw) grad = engine.ReorderToNchwc(grad, inputs[0].Layout);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], grad, engine);
    }

    private static void RoundGradient(Tensor<float> grad, Tensor<float>[] inputs, Tensor<float> output,
        object[] saved, IEngine engine, Dictionary<Tensor<float>, Tensor<float>> grads)
    {
        if (!DifferentiableOps.IsGradientRequired(inputs[0])) return;
        if (!engine.TryGet<CpuEngine>(out var cpu))
            throw new InvalidOperationException("The BF16 CPU product must be differentiated with a CPU engine.");
        var rounded = cpu.BFloat16Boundary(grad, roundForward: true);
        DifferentiableOps.AccumulateGrad(grads, inputs[0], rounded, engine);
    }
}
