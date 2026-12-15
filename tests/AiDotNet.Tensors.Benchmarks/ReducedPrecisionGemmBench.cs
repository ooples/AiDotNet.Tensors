using System;
using System.Diagnostics;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Benchmarks;

/// <summary>
/// <c>--lowp-gemm [sizes]</c>: reduced-precision CPU GEMM against the FP32 engine matmul at square sizes, plus a
/// 1024-wide MLP training step under CPU autocast. Prints the detected ISA and the chosen kernels first.
/// </summary>
internal static class ReducedPrecisionGemmBench
{
    internal static int Run(string[] args)
    {
        Console.WriteLine(CpuReducedPrecision.Describe());
        Console.WriteLine($"BF16 faster than FP32 here: {CpuReducedPrecision.IsFasterThanFloat32(PrecisionMode.BFloat16)}; "
            + $"FP16: {CpuReducedPrecision.IsFasterThanFloat32(PrecisionMode.Float16)}");
        var sizes = args.Length > 1 ? args[1].Split(',').Select(int.Parse).ToArray() : new[] { 256, 512, 1024, 4096 };
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        Console.WriteLine("size | FP32 engine ms | BF16 autocast ms | FP16 autocast ms | BF16 kernel ms | FP16 kernel ms | operand MB fp32/16-bit");
        foreach (int n in sizes)
        {
            var a = Random(n, n, 1);
            var b = Random(n, n, 2);
            int reps = n >= 4096 ? 3 : n >= 1024 ? 10 : 40;
            double fp32 = Time(reps, () => cpu.TensorMatMul(a, b));
            double bf16 = Time(reps, () => { using (cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16)) cpu.TensorMatMul(a, b); });
            double fp16 = Time(reps, () => { using (cpu.EnterCpuMatMulAutocast(PrecisionMode.Float16)) cpu.TensorMatMul(a, b); });
            double kb = KernelTime(ReducedPrecisionFormat.BFloat16, a, b, n, reps);
            double kh = KernelTime(ReducedPrecisionFormat.Float16, a, b, n, reps);
            double mb = 2.0 * n * n * 4 / (1 << 20);
            if (Environment.GetEnvironmentVariable("LOWP_DETAIL") == "1")
            {
                var dst = new ushort[n * n];
                Console.WriteLine($"  convert bf16 {Time(reps, () => ReducedPrecisionGemm.Convert(ReducedPrecisionFormat.BFloat16, a.AsSpan(), dst)):F3} ms, "
                    + $"fp16 {Time(reps, () => ReducedPrecisionGemm.Convert(ReducedPrecisionFormat.Float16, a.AsSpan(), dst)):F3} ms, "
                    + $"alloc {Time(reps, () => new Tensor<float>(new[] { n, n })):F3} ms");
                var a16 = new ushort[n * n]; var b16 = new ushort[n * n];
                Console.WriteLine($"  gemm fresh C {Time(reps, () => ReducedPrecisionGemm.Gemm(ReducedPrecisionFormat.BFloat16, a16, false, b16, false, new float[n * n], n, n, n)):F3} ms, "
                    + $"pooled operands {Time(reps, RentReturn):F3} ms");
                void RentReturn() => System.Buffers.ArrayPool<ushort>.Shared.Return(System.Buffers.ArrayPool<ushort>.Shared.Rent(n * n));
                using (cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16))
                {
                    var sw = Stopwatch.StartNew(); int count = 0;
                    while (sw.ElapsedMilliseconds < 3000) { cpu.TensorMatMul(a, b); count++; }
                    Console.WriteLine($"  autocast steady {sw.Elapsed.TotalMilliseconds / count:F3} ms over {count}");
                }
            }
            Console.WriteLine($"{n} | {fp32:F2} | {bf16:F2} | {fp16:F2} | {kb:F2} | {kh:F2} | {mb:F1}/{mb / 2:F1}");
        }
        MlpStep(cpu);
        return 0;
    }

    /// <summary>
    /// <c>--lowp-dump input output</c>: reads int32 m, n, k then A [m,k] and B [k,n] FP32; writes the BF16 and FP16
    /// autocast products (FP32, [m,n] each) so a script can compare them with PyTorch CPU autocast and fp64.
    /// </summary>
    internal static int Dump(string[] args)
    {
        using var reader = new System.IO.BinaryReader(System.IO.File.OpenRead(args[1]));
        int m = reader.ReadInt32(), n = reader.ReadInt32(), k = reader.ReadInt32();
        float[] Read(int count) => Enumerable.Range(0, count).Select(_ => reader.ReadSingle()).ToArray();
        var a = new Tensor<float>(new[] { m, k }, new Vector<float>(Read(m * k)));
        var b = new Tensor<float>(new[] { k, n }, new Vector<float>(Read(k * n)));
        var cpu = new CpuEngine();
        using var writer = new System.IO.BinaryWriter(System.IO.File.Create(args[2]));
        foreach (var precision in new[] { PrecisionMode.BFloat16, PrecisionMode.Float16 })
        {
            using (cpu.EnterCpuMatMulAutocast(precision))
                foreach (float value in cpu.TensorMatMul(a, b).ToArray()) writer.Write(value);
        }
        return 0;
    }

    private static double KernelTime(ReducedPrecisionFormat format, Tensor<float> a, Tensor<float> b, int n, int reps)
    {
        var a16 = new ushort[n * n];
        var b16 = new ushort[n * n];
        ReducedPrecisionGemm.Convert(format, a.AsSpan(), a16);
        ReducedPrecisionGemm.Convert(format, b.AsSpan(), b16);
        var c = new float[n * n];
        return Time(reps, () => ReducedPrecisionGemm.Gemm(format, a16, false, b16, false, c, n, n, n));
    }

    // Forward + backward of x[256,1024] -> linear 1024 ReLU -> linear 1024 -> sum, eager tape.
    private static void MlpStep(CpuEngine cpu)
    {
        var x = Random(256, 1024, 3);
        var w1 = Random(1024, 1024, 4);
        var w2 = Random(1024, 1024, 5);
        var b1 = Random(1, 1024, 6);
        var bias = cpu.Reshape(b1, new[] { 1024 });
        var parameters = new[] { w1, bias, w2 };
        double Step(PrecisionMode precision) => Time(10, () =>
        {
            using var cast = cpu.EnterCpuMatMulAutocast(precision);
            using var tape = new GradientTape<float>();
            var h = cpu.FusedLinear(x, w1, bias, FusedActivationType.ReLU);
            var loss = cpu.ReduceSum(cpu.TensorMatMul(h, w2), null);
            tape.ComputeGradients(loss, sources: parameters);
        });
        Console.WriteLine($"MLP 256x1024 -> 1024 -> 1024 train step ms: FP32 {Step(PrecisionMode.Float32):F2} | "
            + $"BF16 {Step(PrecisionMode.BFloat16):F2} | FP16 {Step(PrecisionMode.Float16):F2}");
    }

    private static Tensor<float> Random(int rows, int cols, int seed)
    {
        var random = new Random(seed);
        return new Tensor<float>(new[] { rows, cols },
            new Vector<float>(Enumerable.Range(0, rows * cols).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray()));
    }

    // Median of at least reps runs over at least one second, after three warm-up runs.
    private static double Time(int reps, Action action)
    {
        for (int i = 0; i < 3; i++) action();
        var samples = new System.Collections.Generic.List<double>();
        var total = Stopwatch.StartNew();
        while (samples.Count < reps || total.ElapsedMilliseconds < 1000)
        {
            var sw = Stopwatch.StartNew();
            action();
            samples.Add(sw.Elapsed.TotalMilliseconds);
        }
        samples.Sort();
        return samples[samples.Count / 2];
    }
}

/// <summary>
/// <c>--verify-lowp</c>: runs every reduced-precision kernel this CPU (or Intel SDE) supports against an fp64
/// reference and, for the in-order kernels, against the managed kernel bit for bit. Exits non-zero on a mismatch
/// when <c>--require-native</c> is given but the AVX-512-BF16 and AVX-512F FP16 kernels did not run, and when
/// <c>--require-amx</c> is given but the AMX-BF16 kernel did not run.
/// </summary>
internal static class ReducedPrecisionVerify
{
    internal static int Run(string[] args)
    {
        Console.WriteLine(CpuReducedPrecision.Describe());
        bool ok = true;
        var ran = new System.Collections.Generic.HashSet<string>();
        var random = new Random(99);
        var shapes = new[] { (1, 1, 1), (7, 13, 5), (35, 17, 31), (64, 64, 64), (97, 70, 301) };
        foreach (var format in new[] { ReducedPrecisionFormat.BFloat16, ReducedPrecisionFormat.Float16 })
        foreach (var (m, n, k) in shapes)
        foreach (var (ta, tb) in new[] { (false, false), (false, true), (true, false) })
        {
            var a = Enumerable.Range(0, m * k).Select(_ => Round(format, (float)(random.NextDouble() * 4 - 2))).ToArray();
            var b = Enumerable.Range(0, k * n).Select(_ => Round(format, (float)(random.NextDouble() * 4 - 2))).ToArray();
            float[]? portable = null;
            foreach (ReducedPrecisionKernelKind kind in Enum.GetValues(typeof(ReducedPrecisionKernelKind)))
            {
                if (!ReducedPrecisionGemm.IsAvailable(kind, format)) continue;
                ran.Add($"{kind}/{format}");
                var c = new float[m * n];
                ReducedPrecisionGemm.Gemm(format, a, ta, b, tb, c, m, n, k, kind);
                for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double sum = 0, mag = 0;
                    for (int p = 0; p < k; p++)
                    {
                        double x = ReducedPrecisionGemm.Widen(format, ta ? a[p * m + i] : a[i * k + p]);
                        double y = ReducedPrecisionGemm.Widen(format, tb ? b[j * k + p] : b[p * n + j]);
                        sum += x * y; mag += Math.Abs(x * y);
                    }
                    if (!(Math.Abs(c[i * n + j] - sum) <= k * Math.Pow(2, -24) * mag + 1e-30)) // NaN fails too
                    {
                        Console.WriteLine($"MISMATCH {kind} {format} {m}x{n}x{k} tA={ta} tB={tb} C[{i},{j}]={c[i * n + j]} fp64={sum}");
                        ok = false;
                    }
                }
                if (kind == ReducedPrecisionKernelKind.Portable) portable = c;
                else if (kind != ReducedPrecisionKernelKind.Amx && !c.SequenceEqual(portable!))
                {
                    Console.WriteLine($"NOT BIT-EQUAL {kind} {format} {m}x{n}x{k} tA={ta} tB={tb}");
                    ok = false;
                }
            }
        }
        Console.WriteLine("kernels run: " + string.Join(", ", ran.OrderBy(x => x)));
        if (args.Contains("--require-native") && !(ran.Contains("Avx512/BFloat16") && ran.Contains("Avx512/Float16")))
        {
            Console.WriteLine("The AVX-512 kernels were required but did not run.");
            ok = false;
        }
        if (args.Contains("--require-amx") && !ran.Contains("Amx/BFloat16"))
        {
            Console.WriteLine("The AMX-BF16 kernel was required but did not run.");
            ok = false;
        }
        Console.WriteLine(ok ? "verify-lowp: OK" : "verify-lowp: FAILED");
        return ok ? 0 : 1;
    }

    private static ushort Round(ReducedPrecisionFormat format, float value) => format == ReducedPrecisionFormat.BFloat16
        ? ReducedPrecisionGemm.ToBFloat16Bits(value) : ReducedPrecisionGemm.ToHalfBits(value);
}
