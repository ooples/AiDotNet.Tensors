using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using BenchmarkDotNet.Attributes;

namespace AiDotNet.Tensors.Benchmarks;

/// <summary>
/// SimdKernels.DivideScalar (true division) against the reciprocal multiply it replaced (MultiplyScalar by 1 / s,
/// the previous implementation), for float and double.
/// </summary>
[MemoryDiagnoser]
public class DivideScalarBenchmarks
{
    [Params(64, 4096, 1_048_576)]
    public int Length { get; set; }

    private float[] _xf = System.Array.Empty<float>();
    private float[] _rf = System.Array.Empty<float>();
    private double[] _xd = System.Array.Empty<double>();
    private double[] _rd = System.Array.Empty<double>();

    [GlobalSetup]
    public void Setup()
    {
        var rng = RandomHelper.CreateSeededRandom(7);
        _xf = new float[Length];
        _rf = new float[Length];
        _xd = new double[Length];
        _rd = new double[Length];
        for (int i = 0; i < Length; i++)
        {
            _xd[i] = rng.NextDouble() * 200 - 100;
            _xf[i] = (float)_xd[i];
        }
    }

    [Benchmark(Baseline = true)]
    public void Float_ReciprocalMultiply_Before() => SimdKernels.MultiplyScalar(_xf, 1f / 3f, _rf);

    [Benchmark]
    public void Float_TrueDivide_After() => SimdKernels.DivideScalar(_xf, 3f, _rf);

    [Benchmark]
    public void Double_ReciprocalMultiply_Before() => SimdKernels.MultiplyScalar(_xd, 1.0 / 3.0, _rd);

    [Benchmark]
    public void Double_TrueDivide_After() => SimdKernels.DivideScalar(_xd, 3.0, _rd);
}
