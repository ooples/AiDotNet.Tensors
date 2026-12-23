#if NET6_0_OR_GREATER
#nullable enable
using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Linalg.Svd, SvdVals and Eigh with a GPU engine, for entries far from 1 and singular values far apart, where the GPU
/// kernels gave wrong values without an error.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class GpuEngineSpectralAccuracyTests
{
    public interface ILinalgGpuBackend : IDirectGpuBackend, ILinalgBackend, IExtendedLinalgBackend
    {
    }

    private sealed class ReadyLinalg : ILinalgBackend
    {
        public bool LinalgKernelsReady => true;

        public int LinalgEighMaxN => 64;

        public void LinalgCholesky(IGpuBuffer input, IGpuBuffer output, IGpuBuffer info, int batchCount, int n, bool upper) => Launched();

        public void LinalgLuFactor(IGpuBuffer input, IGpuBuffer output, IGpuBuffer pivots, int batchCount, int m, int n) => Launched();

        public void LinalgQrReduced(IGpuBuffer input, IGpuBuffer q, IGpuBuffer r, int batchCount, int m, int n) => Launched();

        public void LinalgEigh(IGpuBuffer input, IGpuBuffer eigenvalues, IGpuBuffer eigenvectors, int batchCount, int n) => Launched();

        private static void Launched() => throw new InvalidOperationException("A GPU kernel was launched.");
    }

    public static TheoryData<int, double, double> Rows() => new()
    {
        { 4, 1.0, 10 }, { 4, 1.0, 1e4 }, { 4, 1e-3, 10 }, { 4, 1e-5, 10 }, { 4, 1e-8, 10 }, { 4, 1e10, 10 }, { 4, 1e18, 10 },
        { 16, 1.0, 100 }, { 16, 1e-7, 100 }
    };

    /// <summary>Runs without a device: the mock fails on every kernel.</summary>
    [Theory]
    [MemberData(nameof(Rows))]
    public void WithAMockBackend_TheResultsAreAccurate(int n, double scale, double condition)
    {
        var backend = MockDirectGpuBackend.CreateAs<ILinalgGpuBackend>(new MockBackendState { Extension = new ReadyLinalg() });
        using var gpu = new DirectGpuEngine(backend);
        using var engine = new DirectGpuTensorEngine(gpu);
        Check(engine, n, scale, condition);
    }

    [SkippableTheory]
    [MemberData(nameof(Rows))]
    public void OnADevice_TheResultsAreAccurate(int n, double scale, double condition)
    {
        using var engine = new DirectGpuTensorEngine();
        Skip.IfNot(engine.IsGpuAvailable, "Needs a GPU backend.");
        Check(engine, n, scale, condition);
    }

    private static void Check(DirectGpuTensorEngine engine, int n, double scale, double condition)
    {
        double[] sizes = Enumerable.Range(0, n).Select(i => scale * Math.Pow(condition, -(double)i / (n - 1))).ToArray();
        double[,] left = Rotation(n, 0.7), right = Rotation(n, 1.9);
        float[] general = Product(left, sizes, right), symmetric = Product(left, sizes.Select((v, i) => i % 2 == 0 ? v : -v).ToArray(), left);
        IEngine previous = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = engine;
            var (u, s, vh) = Linalg.Svd(new Tensor<float>(general, new[] { n, n }), fullMatrices: false);
            Close(sizes, s.GetDataArray(), scale, "singular values");
            Close(sizes, Linalg.SvdVals(new Tensor<float>(general, new[] { n, n })).GetDataArray(), scale, "singular values alone");
            float[] ud = u.GetDataArray(), vd = vh.GetDataArray(), sd = s.GetDataArray();
            Close(general.Select(v => (double)v).ToArray(), Rebuild(n, (r, k) => ud[r * n + k], sd, (k, c) => vd[k * n + c]), scale, "U S Vh");
            Close(Identity(n), Gram(n, ud), 1.0, "U^T U");

            foreach (bool upper in new[] { false, true })
            {
                var (w, v) = Linalg.Eigh(new Tensor<float>(symmetric, new[] { n, n }), upper);
                float[] wd = w.GetDataArray(), ev = v.GetDataArray();
                Close(sizes.Select((x, i) => i % 2 == 0 ? x : -x).OrderBy(x => x).ToArray(), wd, scale, "eigenvalues");
                Close(symmetric.Select(x => (double)x).ToArray(), Rebuild(n, (r, k) => ev[r * n + k], wd, (k, c) => ev[c * n + k]), scale, "V W V^T");
                Close(Identity(n), Gram(n, ev), 1.0, "V^T V");
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    // LAPACK in float stays below 1e-7 on such matrices, plus the rounding of the input to float.
    private static void Close(double[] expected, float[] actual, double scale, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = expected.Zip(actual, (e, a) => Math.Abs(e - a)).Max() / scale;
        Assert.True(error < 2e-6, $"{what}: off by {error:E1} of the largest");
    }

    private static double[,] Rotation(int n, double angle)
    {
        var q = new double[n, n];
        for (int i = 0; i < n; i++) q[i, i] = 1.0;
        for (int p = 0; p < n; p++)
            for (int o = p + 1; o < n; o++)
            {
                double c = Math.Cos(angle + p + 2 * o), s = Math.Sin(angle + p + 2 * o);
                for (int r = 0; r < n; r++) (q[r, p], q[r, o]) = (c * q[r, p] - s * q[r, o], s * q[r, p] + c * q[r, o]);
            }
        return q;
    }

    private static float[] Product(double[,] left, double[] sizes, double[,] right)
    {
        int n = sizes.Length;
        var a = new float[n * n];
        for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++) a[r * n + c] = (float)Enumerable.Range(0, n).Sum(k => left[r, k] * sizes[k] * right[c, k]);
        return a;
    }

    private static float[] Rebuild(int n, Func<int, int, double> left, float[] sizes, Func<int, int, double> right)
    {
        var a = new float[n * n];
        for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++) a[r * n + c] = (float)Enumerable.Range(0, n).Sum(k => left(r, k) * sizes[k] * right(k, c));
        return a;
    }

    private static float[] Gram(int n, float[] q)
    {
        var a = new float[n * n];
        for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++) a[r * n + c] = (float)Enumerable.Range(0, n).Sum(k => (double)q[k * n + r] * q[k * n + c]);
        return a;
    }

    private static double[] Identity(int n) => Enumerable.Range(0, n * n).Select(i => i / n == i % n ? 1.0 : 0.0).ToArray();
}
#endif
