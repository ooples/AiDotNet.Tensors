using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// CPU autocast products (BF16 and FP16) run the reduced-precision kernels: forward and both gradients
/// against an fp64 reference on the rounded operands, eager against compiled.
/// </summary>
public class CpuReducedPrecisionAutocastTests
{
    private static ReducedPrecisionFormat Format(PrecisionMode precision)
        => precision == PrecisionMode.BFloat16 ? ReducedPrecisionFormat.BFloat16 : ReducedPrecisionFormat.Float16;

    private static double Rounded(PrecisionMode precision, float value)
    {
        var format = Format(precision);
        return format == ReducedPrecisionFormat.BFloat16
            ? ReducedPrecisionGemm.BFloat16BitsToSingle(ReducedPrecisionGemm.ToBFloat16Bits(value))
            : ReducedPrecisionGemm.HalfBitsToSingle(ReducedPrecisionGemm.ToHalfBits(value));
    }

    private static Tensor<float> Random(int seed, params int[] shape)
    {
        var random = new Random(seed);
        int length = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<float>(shape, new Vector<float>(Enumerable.Range(0, length)
            .Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray()));
    }

    // |got - reference| within FP32 accumulation of exact products: count·2^-24·Σ|terms|.
    private static void Near(double reference, double magnitude, int count, float got, string what)
        => Assert.True(Math.Abs(got - reference) <= count * Math.Pow(2, -24) * magnitude + 1e-12,
            $"{what}: {got} vs fp64 {reference}");

    [Theory]
    [InlineData(PrecisionMode.BFloat16, false)]
    [InlineData(PrecisionMode.BFloat16, true)]
    [InlineData(PrecisionMode.Float16, false)]
    [InlineData(PrecisionMode.Float16, true)]
    public void MatMulAndItsGradientsMatchFp64OnRoundedOperands(PrecisionMode precision, bool transposed)
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        int m = 37, k = 70, n = 29;
        var a = Random(1, m, k);
        var b = transposed ? Random(2, n, k) : Random(2, k, n);
        var seed = Random(3, m, n);
        double B(int p, int j) => Rounded(precision, transposed ? b.GetFlat(j * k + p) : b.GetFlat(p * n + j));
        double A(int i, int p) => Rounded(precision, a.GetFlat(i * k + p));
        double G(int i, int j) => Rounded(precision, seed.GetFlat(i * n + j));

        using var tape = new GradientTape<float>();
        Tensor<float> product;
        using (cpu.EnterCpuMatMulAutocast(precision))
            product = transposed ? cpu.TensorMatMulTransposed(a, b) : cpu.TensorMatMul(a, b);
        var grads = tape.ComputeGradients(cpu.ReduceSum(cpu.TensorMultiply(product, seed), null), sources: new[] { a, b });

        for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
        {
            double sum = 0, mag = 0;
            for (int p = 0; p < k; p++) { sum += A(i, p) * B(p, j); mag += Math.Abs(A(i, p) * B(p, j)); }
            Near(sum, mag, k, product.GetFlat(i * n + j), $"C[{i},{j}]");
        }
        for (int i = 0; i < m; i++)
        for (int p = 0; p < k; p++)
        {
            double sum = 0, mag = 0;
            for (int j = 0; j < n; j++) { sum += G(i, j) * B(p, j); mag += Math.Abs(G(i, j) * B(p, j)); }
            Near(sum, mag, n, grads[a].GetFlat(i * k + p), $"dA[{i},{p}]");
        }
        for (int p = 0; p < k; p++)
        for (int j = 0; j < n; j++)
        {
            double sum = 0, mag = 0;
            for (int i = 0; i < m; i++) { sum += A(i, p) * G(i, j); mag += Math.Abs(A(i, p) * G(i, j)); }
            Near(sum, mag, m, grads[b].GetFlat(transposed ? j * k + p : p * n + j), $"dB[{p},{j}]");
        }
    }

    [Theory]
    [InlineData(PrecisionMode.BFloat16)]
    [InlineData(PrecisionMode.Float16)]
    public void BatchedFlattenedAndBroadcastMatMulsMatchTheUnbatchedProducts(PrecisionMode precision)
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        var a = Random(4, 2, 3, 5, 4);
        var batched = Random(5, 2, 3, 4, 6);
        var shared = Random(6, 4, 6);
        var broadcast = cpu.Reshape(shared, new[] { 1, 1, 4, 6 });
        using var tape = new GradientTape<float>();
        Tensor<float> perBatch, flat, broad;
        using (cpu.EnterCpuMatMulAutocast(precision))
        {
            perBatch = cpu.TensorMatMul(a, batched);
            flat = cpu.TensorMatMul(a, shared);
            broad = cpu.TensorMatMul(a, broadcast);
        }
        Assert.Equal(new[] { 2, 3, 5, 6 }, perBatch.Shape.ToArray());
        Assert.Equal(flat.ToArray(), broad.ToArray());
        var grads = tape.ComputeGradients(cpu.ReduceSum(broad, null), sources: new[] { a, broadcast });
        for (int batch = 0; batch < 6; batch++)
        {
            var slice = new Tensor<float>(new[] { 5, 4 }, new Vector<float>(a.ToArray().Skip(batch * 20).Take(20).ToArray()));
            var right = new Tensor<float>(new[] { 4, 6 }, new Vector<float>(batched.ToArray().Skip(batch * 24).Take(24).ToArray()));
            using (cpu.EnterCpuMatMulAutocast(precision))
                Assert.Equal(cpu.TensorMatMul(slice, right).ToArray(), perBatch.ToArray().Skip(batch * 30).Take(30).ToArray());
        }
        // d(broadcast) sums the six batches of Aᵀ·1: compare with fp64 of the rounded operands.
        for (int p = 0; p < 4; p++)
        for (int j = 0; j < 6; j++)
        {
            double sum = 0, mag = 0;
            for (int row = 0; row < 30; row++) { double v = Rounded(precision, a.GetFlat(row * 4 + p)); sum += v; mag += Math.Abs(v); }
            Near(sum, mag, 30, grads[broadcast].GetFlat(p * 6 + j), $"dB[{p},{j}]");
        }
    }

    [Theory]
    [InlineData(PrecisionMode.BFloat16)]
    [InlineData(PrecisionMode.Float16)]
    public void StridedPaddedDilatedConvAndItsGradientsMatchFp64(PrecisionMode precision)
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        int batch = 2, channels = 3, height = 9, width = 8, filters = 4, kh = 3, kw = 2;
        int[] stride = { 2, 1 }, padding = { 1, 2 }, dilation = { 2, 1 };
        var x = Random(7, batch, channels, height, width);
        var w = Random(8, filters, channels, kh, kw);
        int oh = (height + 2 * padding[0] - dilation[0] * (kh - 1) - 1) / stride[0] + 1;
        int ow = (width + 2 * padding[1] - dilation[1] * (kw - 1) - 1) / stride[1] + 1;
        var seed = Random(9, batch, filters, oh, ow);
        using var tape = new GradientTape<float>();
        Tensor<float> y;
        using (cpu.EnterCpuMatMulAutocast(precision))
            y = cpu.Conv2D(x, w, stride, padding, dilation);
        Assert.Equal(new[] { batch, filters, oh, ow }, y.Shape.ToArray());
        var grads = tape.ComputeGradients(cpu.ReduceSum(cpu.TensorMultiply(y, seed), null), sources: new[] { x, w });

        double X(int n, int c, int i, int j) => (uint)i < (uint)height && (uint)j < (uint)width
            ? Rounded(precision, x.GetFlat(((n * channels + c) * height + i) * width + j)) : 0;
        double W(int f, int c, int i, int j) => Rounded(precision, w.GetFlat(((f * channels + c) * kh + i) * kw + j));
        double G(int n, int f, int i, int j) => Rounded(precision, seed.GetFlat(((n * filters + f) * oh + i) * ow + j));
        var dx = new double[x.Length];
        var dxMag = new double[x.Length];
        var dw = new double[w.Length];
        var dwMag = new double[w.Length];
        for (int n = 0; n < batch; n++)
        for (int f = 0; f < filters; f++)
        for (int i = 0; i < oh; i++)
        for (int j = 0; j < ow; j++)
        {
            double sum = 0, mag = 0;
            for (int c = 0; c < channels; c++)
            for (int r = 0; r < kh; r++)
            for (int s = 0; s < kw; s++)
            {
                int ii = i * stride[0] - padding[0] + r * dilation[0], jj = j * stride[1] - padding[1] + s * dilation[1];
                double term = X(n, c, ii, jj) * W(f, c, r, s);
                sum += term; mag += Math.Abs(term);
                double g = G(n, f, i, j);
                int wi = ((f * channels + c) * kh + r) * kw + s;
                dw[wi] += g * X(n, c, ii, jj); dwMag[wi] += Math.Abs(g * X(n, c, ii, jj));
                if ((uint)ii < (uint)height && (uint)jj < (uint)width)
                {
                    int xi = ((n * channels + c) * height + ii) * width + jj;
                    dx[xi] += g * W(f, c, r, s); dxMag[xi] += Math.Abs(g * W(f, c, r, s));
                }
            }
            Near(sum, mag, channels * kh * kw, y.GetFlat(((n * filters + f) * oh + i) * ow + j), "y");
        }
        for (int i = 0; i < dw.Length; i++) Near(dw[i], dwMag[i], batch * oh * ow, grads[w].GetFlat(i), $"dW[{i}]");
        for (int i = 0; i < dx.Length; i++) Near(dx[i], dxMag[i], filters * kh * kw * 2, grads[x].GetFlat(i), $"dX[{i}]");
    }

    [Theory]
    [InlineData(PrecisionMode.BFloat16)]
    [InlineData(PrecisionMode.Float16)]
    public void CompiledTrainingPlanReproducesTheEagerProductsAndGradients(PrecisionMode precision)
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        var x = Random(10, 2, 3, 6, 5);
        var w = Random(11, 4, 3, 3, 3);
        var bias = Random(12, 4);
        var proj = Random(13, 4 * 4 * 3, 7);
        var parameters = new[] { w, bias, proj };
        Tensor<float> Loss()
        {
            var conv = cpu.FusedConv2D(x, w, bias, 1, 1, 0, 0, 1, 1, FusedActivationType.ReLU);
            var flat = cpu.Reshape(conv, new[] { 2, 4 * 4 * 3 });
            return cpu.ReduceSum(cpu.TensorMatMul(flat, proj), null);
        }
        ICompiledTrainingPlan<float> plan;
        using (cpu.EnterCpuMatMulAutocast(precision))
        using (var graph = GraphMode.Enable())
        {
            Loss();
            plan = graph.CompileTraining(parameters);
        }
        using (plan)
        {
            float compiled = plan.Step().GetFlat(0);
            using var cast = cpu.EnterCpuMatMulAutocast(precision);
            using var tape = new GradientTape<float>();
            var eager = Loss();
            Assert.Equal(eager.GetFlat(0), compiled);
            var eagerGrads = tape.ComputeGradients(eager, sources: parameters);
            for (int i = 0; i < parameters.Length; i++)
                Assert.Equal(eagerGrads[parameters[i]].ToArray(), plan.Gradients[i].ToArray());
        }
    }

    [Theory]
    [InlineData(PrecisionMode.BFloat16, "matmul")]
    [InlineData(PrecisionMode.BFloat16, "transposed")]
    [InlineData(PrecisionMode.BFloat16, "batched")]
    [InlineData(PrecisionMode.BFloat16, "conv")]
    [InlineData(PrecisionMode.Float16, "matmul")]
    [InlineData(PrecisionMode.Float16, "conv")]
    public void CreateGraphGradientsStayDifferentiableThroughTheOtherOperand(PrecisionMode precision, string kind)
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        bool conv = kind == "conv";
        var a = conv ? new Tensor<float>(new[] { 1, 1, 1, 2 }, new Vector<float>(new[] { 0.7f, -1.3f }))
            : kind == "batched" ? Random(20, 2, 1, 2) : Random(20, 1, 2);
        var b = conv ? new Tensor<float>(new[] { 1, 1, 1, 1 }, new Vector<float>(new[] { 1.013f }))
            : kind == "transposed" ? Random(21, 1, 2) : kind == "batched" ? Random(21, 2, 2, 1) : Random(21, 2, 1);
        using var tape = new GradientTape<float>();
        Tensor<float> product;
        using (cpu.EnterCpuMatMulAutocast(precision))
            product = conv ? cpu.Conv2D(a, b) : kind == "transposed" ? cpu.TensorMatMulTransposed(a, b) : cpu.TensorMatMul(a, b);
        var first = tape.ComputeGradients(cpu.ReduceSum(product, null), new[] { a, b }, createGraph: true);
        // penalty = Σ dA²; dA is the rounded other operand (B, or W per pixel), so dPenalty/dB = 2·round(B)·uses.
        var penalty = cpu.ReduceSum(cpu.TensorMultiply(first[a], first[a]), null);
        var second = tape.ComputeGradients(penalty, new[] { b });
        Assert.True(second.TryGetValue(b, out var gradB) && gradB is not null, "dA lost its dependence on B");
        int uses = conv ? 2 : kind == "batched" ? 1 : a.Shape[a.Rank - 2];
        for (int i = 0; i < b.Length; i++)
        {
            double expected = 2 * Rounded(precision, b.GetFlat(i)) * uses;
            Assert.True(Math.Abs(gradB!.GetFlat(i) - expected) <= 1e-5 * Math.Abs(expected) + 1e-7,
                $"{kind} d2[{i}] = {gradB.GetFlat(i)}, expected {expected}");
        }
    }

    [Theory]
    [InlineData(PrecisionMode.BFloat16)]
    [InlineData(PrecisionMode.Float16)]
    public void CreateGraphKernelGradientStaysConnectedToAPackedInput(PrecisionMode precision)
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        var plain = new Tensor<float>(new[] { 1, 8, 1, 2 },
            new Vector<float>(Enumerable.Range(0, 16).Select(i => 0.25f + i / 16f).ToArray()));
        var x = cpu.ReorderToNchwc(plain, TensorLayout.Nchwc8);
        var w = new Tensor<float>(new[] { 1, 8, 1, 1 }, new Vector<float>(Enumerable.Repeat(1f, 8).ToArray()));
        using var tape = new GradientTape<float>();
        Tensor<float> y;
        using (cpu.EnterCpuMatMulAutocast(precision))
            y = cpu.Conv2D(x, w);
        var first = tape.ComputeGradients(cpu.ReduceSum(y, null), new[] { x, w }, createGraph: true);
        // dW[c] = Σ_p round(x[c,p]); penalty = Σ_c dW[c]^2, so dPenalty/dx[c,p] = 2·dW[c].
        var penalty = cpu.ReduceSum(cpu.TensorMultiply(first[w], first[w]), null);
        var second = tape.ComputeGradients(penalty, new[] { x });
        Assert.True(second.TryGetValue(x, out var gradX) && gradX is not null, "dW lost its dependence on the packed input");
        var logical = cpu.ReorderToNchw(gradX!);
        for (int c = 0; c < 8; c++)
        {
            double dW = Rounded(precision, plain.GetFlat(2 * c)) + Rounded(precision, plain.GetFlat(2 * c + 1));
            for (int p = 0; p < 2; p++)
                Assert.True(Math.Abs(logical.GetFlat(2 * c + p) - 2 * dW) <= 1e-5 * Math.Abs(2 * dW),
                    $"dx[{c},{p}] = {logical.GetFlat(2 * c + p)}, expected {2 * dW}");
        }
    }
}
