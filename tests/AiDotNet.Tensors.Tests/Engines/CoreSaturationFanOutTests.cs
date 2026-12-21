using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// #653 phase 2: the ops that ran on one thread at every size now fan out -- trailing-repeat broadcast add/multiply,
/// 2-D ReduceSum, single-axis ReduceMean and large strided Contiguous() copies. The issue's correctness gate is
/// bit-identical output at any thread count, so every case runs at DOP 1 and DOP 16 and the results must match exactly,
/// and against an independent element-by-element reference. A reduction over a contiguous row follows the fixed SIMD
/// summation tree documented on SimdKernels.FixedTreeSum (re-implemented here from that description); a reduction over
/// a strided axis follows increasing index order.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class CoreSaturationFanOutTests
{
    private static Tensor<T> Filled<T>(int salt, params int[] shape)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var t = new Tensor<T>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = ops.FromDouble(Math.Sin((i + salt) * 0.731) * 3 + (i % 11) * 0.125);
        return t;
    }

    private static Tensor<T> AtDop<T>(int dop, Func<Tensor<T>> run)
    {
        int previous = CpuParallelSettings.MaxDegreeOfParallelism;
        CpuParallelSettings.MaxDegreeOfParallelism = dop;
        try { var r = run(); return r.Contiguous(); }
        finally { CpuParallelSettings.MaxDegreeOfParallelism = previous; }
    }

    private static void AssertBitIdentical<T>(Tensor<T> serial, Tensor<T> parallel, string what)
    {
        Assert.Equal(serial._shape, parallel._shape);
        for (int i = 0; i < serial.Length; i++)
            Assert.True(serial[i]!.Equals(parallel[i]), $"{what}: element {i} differs between DOP 1 ({serial[i]}) and DOP 16 ({parallel[i]})");
    }

    [Theory]
    [InlineData(false, 4096, 96)]   // below the 1M fan-out floor: the typed serial loop
    [InlineData(false, 10923, 97)]  // ~1.06M elements, ragged row: the fanned-out typed loop
    [InlineData(true, 10923, 97)]
    [InlineData(false, 7, 33)]   // below the grain: the serial path
    public void TrailingRepeatBroadcast_FansOut_BitIdentical(bool multiply, int rows, int cols)
    {
        var engine = new CpuEngine();
        foreach (var useDouble in new[] { false, true })
        {
            if (useDouble) Check<double>(); else Check<float>();
        }

        void Check<T>()
        {
            var ops = MathHelper.GetNumericOperations<T>();
            var x = Filled<T>(1, rows, cols); var bias = Filled<T>(2, cols);
            Func<Tensor<T>> run = () => multiply ? engine.TensorBroadcastMultiply(x, bias) : engine.TensorBroadcastAdd(x, bias);
            var s = AtDop(1, run); var p = AtDop(16, run);
            AssertBitIdentical(s, p, $"{typeof(T).Name} {(multiply ? "mul" : "add")}");
            for (int i = 0; i < rows * cols; i += 997)
            {
                T expected = multiply ? ops.Multiply(x[i], bias[i % cols]) : ops.Add(x[i], bias[i % cols]);
                Assert.Equal(expected, p[i]);
            }
        }
    }

    [Theory]
    [InlineData(0, 3000, 300)]
    [InlineData(1, 3000, 300)]
    [InlineData(0, 40, 4500)]   // wider than one accumulation range (2048 columns), ragged
    [InlineData(0, 513, 1000)]  // split into narrow column ranges (whole 32-column units), ragged
    public void ReduceSum2D_FansOut_BitIdenticalToFixedOrder(int axis, int rows, int cols)
    {
        var engine = new CpuEngine();
        var xd = Filled<double>(3, rows, cols); var xf = Filled<float>(3, rows, cols);
        AssertBitIdentical(AtDop(1, () => engine.ReduceSum(xd, new[] { axis })), AtDop(16, () => engine.ReduceSum(xd, new[] { axis })), "double sum");
        var pf = AtDop(16, () => engine.ReduceSum(xf, new[] { axis }));
        AssertBitIdentical(AtDop(1, () => engine.ReduceSum(xf, new[] { axis })), pf, "float sum");
        // Independent references: a column sum accumulates down the rows in order; a row sum follows the fixed tree.
        var pd = AtDop(16, () => engine.ReduceSum(xd, new[] { axis }));
        int outLen = axis == 0 ? cols : rows;
        for (int k = 0; k < outLen; k++)
        {
            if (axis == 0)
            {
                float acc = 0;
                for (int r = 0; r < rows; r++) acc += xf[r * cols + k];
                Assert.Equal(acc, pf[k]);
            }
            else
            {
                Assert.Equal(FixedTreeReference(Row(xf, k * cols, cols)), pf[k]);
                Assert.Equal(FixedTreeReference(Row(xd, k * cols, cols)), pd[k]);
            }
        }
    }

    private static T[] Row<T>(Tensor<T> x, int start, int length)
    {
        var row = new T[length];
        for (int c = 0; c < length; c++) row[c] = x[start + c];
        return row;
    }

    /// <summary>
    /// The float fixed tree, written from its description on SimdKernels.FixedTreeSum. Full 256-element groups: eight
    /// 8-lane float accumulators from zero, F_u[l] += x[256g + 64b + 8u + l] for b = 0..3, then each F_u's halves
    /// (lanes 0..3, 4..7) widened and added to double accumulator D[(2u + h) mod 4]. V = (D0+D1)+(D2+D3); leftover
    /// 4-element chunks go into a double accumulator B; each 4-lane vector folds as (v0+v2)+(v1+v3). The double result is
    /// 0 + fold(V) + fold(B), then the remaining elements in order, rounded to float once.
    /// </summary>
    private static float FixedTreeReference(float[] x)
    {
        // Rows longer than SimdKernels.FixedTreeSegment: consecutive segments, each a block tree, added in order in double.
        const int segment = 1 << 16;
        if (x.Length <= segment) return (float)FixedTreeBlockReference(x);
        double total = 0.0;
        for (int s = 0; s < x.Length; s += segment)
            { int len = Math.Min(segment, x.Length - s); var seg = new float[len]; Array.Copy(x, s, seg, 0, len); total += FixedTreeBlockReference(seg); }
        return (float)total;
    }

    private static double FixedTreeBlockReference(float[] x)
    {
        int i = 0; double sum = 0.0;
        if (x.Length >= 256)
        {
            var d = new double[4, 4];
            for (; i + 256 <= x.Length; i += 256)
            {
                var f = new float[8, 8];
                for (int b = 0; b < 4; b++)
                    for (int u = 0; u < 8; u++) for (int l = 0; l < 8; l++) f[u, l] += x[i + 64 * b + 8 * u + l];
                bool finite = true;
                foreach (float p in f) finite &= !float.IsNaN(p - p);
                for (int u = 0; u < 8; u++)
                    for (int h = 0; h < 2; h++)
                        for (int l = 0; l < 4; l++)
                        {
                            // A group with a non-finite float partial is redone in double from its inputs.
                            double w = f[u, 4 * h + l];
                            if (!finite)
                            {
                                w = 0.0;
                                for (int b = 0; b < 4; b++) w += x[i + 64 * b + 8 * u + 4 * h + l];
                            }
                            d[(2 * u + h) % 4, l] += w;
                        }
            }
            var v = new double[4];
            for (int l = 0; l < 4; l++) v[l] = (d[0, l] + d[1, l]) + (d[2, l] + d[3, l]);
            sum += (v[0] + v[2]) + (v[1] + v[3]);
        }
        if (x.Length - i >= 4)
        {
            var b = new double[4];
            for (; i + 4 <= x.Length; i += 4) for (int l = 0; l < 4; l++) b[l] += x[i + l];
            sum += (b[0] + b[2]) + (b[1] + b[3]);
        }
        for (; i < x.Length; i++) sum += x[i];
        return sum;
    }

    /// <summary>The double fixed tree: 4 lanes, four accumulators combined as (A0+A1)+(A2+A3), fold (v0+v2)+(v1+v3).</summary>
    private static double FixedTreeReference(double[] x)
    {
        const int lanes = 4, accs = 4;
        int i = 0; double sum = 0.0;
        if (x.Length >= lanes * accs)
        {
            var a = new double[accs, lanes];
            for (; i + lanes * accs <= x.Length; i += lanes * accs)
                for (int u = 0; u < accs; u++) for (int l = 0; l < lanes; l++) a[u, l] += x[i + u * lanes + l];
            var v = new double[lanes];
            for (int l = 0; l < lanes; l++) v[l] = (a[0, l] + a[1, l]) + (a[2, l] + a[3, l]);
            sum += (v[0] + v[2]) + (v[1] + v[3]);
        }
        if (x.Length - i >= lanes)
        {
            var b = new double[lanes];
            for (; i + lanes <= x.Length; i += lanes) for (int l = 0; l < lanes; l++) b[l] += x[i + l];
            sum += (b[0] + b[2]) + (b[1] + b[3]);
        }
        for (; i < x.Length; i++) sum += x[i];
        return sum;
    }

    [Fact]
    public unsafe void FixedTreeSum_IsTheDocumentedTree_OnEveryPath()
    {
        // Every length class: below one chunk, chunks only, blocks plus chunks plus a tail, and long rows. The
        // dispatching kernel (AVX where present) and the scalar emulation must both equal the reference bit for bit,
        // so the same row sums to the same bits on any instruction set.
        int[] lengths = { 0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 63, 64, 65, 71, 72, 127, 128, 129, 255, 256, 257, 260, 300, 2048, 4097,
            65536, 65537, 200003 };
        var rng = RandomHelper.CreateSeededRandom(653);
        foreach (int n in lengths)
        {
            var f = new float[n]; var d = new double[n];
            for (int k = 0; k < n; k++) { d[k] = (rng.NextDouble() - 0.5) * Math.Pow(10, rng.Next(-3, 4)); f[k] = (float)d[k]; }
            float ef = FixedTreeReference(f); double ed = FixedTreeReference(d);
            fixed (float* pf = f)
            fixed (double* pd = d)
            {
                Assert.Equal(TestHelpers.MathCompat.SingleToInt32Bits(ef), TestHelpers.MathCompat.SingleToInt32Bits(SimdKernels.FixedTreeSum(pf, n)));
                Assert.Equal(TestHelpers.MathCompat.SingleToInt32Bits(ef), TestHelpers.MathCompat.SingleToInt32Bits(SimdKernels.FixedTreeSumScalar(pf, n)));
                // A long row's segments summed across threads give the same bits as one thread.
                Assert.Equal(TestHelpers.MathCompat.SingleToInt32Bits(ef), TestHelpers.MathCompat.SingleToInt32Bits(SimdKernels.FixedTreeSumParallel(pf, n)));
                Assert.Equal(BitConverter.DoubleToInt64Bits(ed), BitConverter.DoubleToInt64Bits(SimdKernels.FixedTreeSum(pd, n)));
                Assert.Equal(BitConverter.DoubleToInt64Bits(ed), BitConverter.DoubleToInt64Bits(SimdKernels.FixedTreeSumScalar(pd, n)));
            }
        }
    }

    [Theory]
    [InlineData(new[] { 2048, 128 }, 0)]
    [InlineData(new[] { 2048, 128 }, 1)]
    [InlineData(new[] { 16, 64, 96 }, 1)]
    [InlineData(new[] { 16, 64, 96 }, 2)]
    [InlineData(new[] { 40, 4500 }, 0)]       // one outer row wider than an accumulation range (2048), ragged
    [InlineData(new[] { 3, 50, 2100 }, 1)]    // several outer rows, each just past one range
    public void ReduceMeanSingleAxis_FansOut_BitIdenticalToFixedOrder(int[] shape, int axis)
    {
        var engine = new CpuEngine();
        var x = Filled<float>(5, shape);
        var p = AtDop(16, () => engine.ReduceMean(x, new[] { axis }, keepDims: false));
        AssertBitIdentical(AtDop(1, () => engine.ReduceMean(x, new[] { axis }, keepDims: false)), p, "float mean");
        int outer = 1, inner = 1;
        for (int d = 0; d < axis; d++) outer *= shape[d];
        for (int d = axis + 1; d < shape.Length; d++) inner *= shape[d];
        for (int o = 0; o < outer; o++)
            for (int j = 0; j < inner; j++)
            {
                // The last axis is a contiguous row: the fixed tree. Any other axis is strided: increasing order.
                float acc;
                if (inner == 1) acc = FixedTreeReference(Row(x, o * shape[axis], shape[axis]));
                else
                {
                    acc = 0;
                    for (int a = 0; a < shape[axis]; a++) acc += x[(o * shape[axis] + a) * inner + j];
                }
                Assert.Equal(acc * (1.0f / shape[axis]), p[o * inner + j]);
            }
    }

    [Theory]
    [InlineData("transpose2d")]
    [InlineData("transposeThin")]     // [6144, 32] -> [32, 6144]: one row of 32 x 32 tiles, split over inner tiles
    [InlineData("transposeRagged")]   // neither extent a multiple of the tile
    [InlineData("permute021")]
    [InlineData("permute102")]
    [InlineData("narrowed")]
    public void LargeStridedContiguous_FansOut_MatchesElementwise(string kind)
    {
        var engine = new CpuEngine();
        Tensor<float> View()
        {
            return kind switch
            {
                "transpose2d" => engine.TensorPermute(Filled<float>(7, 520, 300), new[] { 1, 0 }),
                "transposeThin" => engine.TensorPermute(Filled<float>(7, 6144, 32), new[] { 1, 0 }),
                "transposeRagged" => engine.TensorPermute(Filled<float>(7, 70, 3001), new[] { 1, 0 }),
                "permute021" => engine.TensorPermute(Filled<float>(7, 8, 120, 90), new[] { 0, 2, 1 }),
                "permute102" => engine.TensorPermute(Filled<float>(7, 120, 8, 90), new[] { 1, 0, 2 }),
                _ => engine.TensorNarrow(Filled<float>(7, 8, 140, 96), 1, 10, 100),
            };
        }
        var view = View();
        Assert.False(view.IsContiguous);
        Assert.True(view.Length >= 64 * 1024, "the case must exercise the parallel copy");
        var p = AtDop(16, () => View());
        AssertBitIdentical(AtDop(1, () => View()), p, kind);
        // Reference: index the view element by element.
        var idx = new int[view.Rank];
        for (int flat = 0; flat < view.Length; flat++)
        {
            int rem = flat;
            for (int d = view.Rank - 1; d >= 0; d--) { idx[d] = rem % view._shape[d]; rem /= view._shape[d]; }
            Assert.Equal(view[idx], p[flat]);
        }
    }

    // ELU fans out in vector-aligned chunks: equal to one whole-array SIMD pass (the pre-#653 result) at every DOP.
    [Theory]
    [InlineData(4096 * 96)]
    [InlineData(1_000_003)]   // a ragged tail
    [InlineData(1000)]        // below the grain
    public void Elu_FansOut_EqualsWholeArrayPass(int n)
    {
        var engine = new CpuEngine();
        var xf = Filled<float>(5, n);
        var xd = Filled<double>(5, n);
        var refF = new float[n];
        unsafe
        {
            fixed (float* src = xf.GetDataArray())
            fixed (float* dst = refF)
                SimdKernels.ELUUnsafe(src, dst, n, 0.7f);   // the engine's float kernel, one whole-array pass
        }
        var refD = new double[n];
        SimdKernels.ELU(xd.AsSpan(), 0.7, refD);
        foreach (int dop in new[] { 1, 16, 64 })
        {
            var f = AtDop(dop, () => engine.ELU(xf, 0.7));
            var d = AtDop(dop, () => engine.ELU(xd, 0.7));
            for (int i = 0; i < n; i++)
            {
                Assert.True(f[i].Equals(refF[i]), $"float elu[{i}] at DOP {dop}: {f[i]} vs {refF[i]}");
                Assert.True(d[i].Equals(refD[i]), $"double elu[{i}] at DOP {dop}: {d[i]} vs {refD[i]}");
            }
        }
    }

    // Concat copies row blocks in parallel: element-for-element equal to the inputs, any axis, any DOP.
    [Theory]
    [InlineData(1)]
    [InlineData(0)]
    [InlineData(2)]
    public void Concat_FansOut_CopiesEveryBlock(int axis)
    {
        var engine = new CpuEngine();
        var a = Filled<float>(6, 300, 70, 9);
        var b = Filled<float>(7, axis == 0 ? 120 : 300, axis == 1 ? 33 : 70, axis == 2 ? 4 : 9);
        foreach (int dop in new[] { 1, 16 })
        {
            var r = AtDop(dop, () => engine.Concat(new[] { a, b }, axis));
            int[] s = r._shape;
            for (int i = 0; i < r.Length; i += 7)
            {
                int i2 = i % s[2], i1 = i / s[2] % s[1], i0 = i / (s[1] * s[2]);
                int[] c = { i0, i1, i2 };
                var src = c[axis] < a._shape[axis] ? a : b;
                if (src == b) c[axis] -= a._shape[axis];
                Assert.Equal(src[(c[0] * src._shape[1] + c[1]) * src._shape[2] + c[2]], r[i]);
            }
        }
    }

    // Single-axis ReduceMax fans out: values and absolute argmax indices equal the serial semantics (a -infinity start,
    // as ReduceMaxSeed: strictly-greater updates so the first maximum wins and NaN never does, and an all -infinity row
    // reduces to -infinity with index -1; it used to start at float.MinValue and report -3.4e38 for that row).
    [Theory]
    [InlineData(1)]
    [InlineData(0)]
    [InlineData(2)]
    public void ReduceMaxSingleAxis_FansOut_MatchesSerialSemantics(int axis)
    {
        var engine = new CpuEngine();
        var x = Filled<float>(8, 600, 5, 200);
        for (int i = 0; i < x.Length; i += 37) x[i] = float.NaN;
        for (int i = 3; i < x.Length; i += 53) x[i] = 2.0f;   // ties
        for (int j = 0; j < 200; j++) for (int a = 0; a < 5; a++) x[(1 * 5 + a) * 200 + j] = float.NegativeInfinity;   // an all -inf slab
        {
            // A tied maximum at two positions along the reduced axis for every cell of the first outer row: the first
            // occurrence must win.
            int[] sh = x._shape;
            int innerT = 1;
            for (int d = axis + 1; d < 3; d++) innerT *= sh[d];
            for (int j = 0; j < innerT; j++)
            {
                x[(0 * sh[axis] + 1) * innerT + j] = 1e6f;
                x[(0 * sh[axis] + sh[axis] - 1) * innerT + j] = 1e6f;
            }
        }
        foreach (int dop in new[] { 1, 16 })
        {
            int[] idx = Array.Empty<int>();
            var r = AtDop(dop, () => engine.ReduceMax(x, new[] { axis }, false, out idx));
            int[] shape = x._shape;
            int outer = 1, inner = 1;
            for (int d = 0; d < axis; d++) outer *= shape[d];
            for (int d = axis + 1; d < 3; d++) inner *= shape[d];
            for (int o = 0; o < outer; o++)
                for (int j = 0; j < inner; j++)
                {
                    float best = float.NegativeInfinity; int bi = -1;
                    for (int a = 0; a < shape[axis]; a++)
                    {
                        int flat = (o * shape[axis] + a) * inner + j;
                        // The serial rule: a value is taken when strictly greater, and the first NaN is taken and kept
                        // (a NaN in the reduced range is the result, as for NumPy and PyTorch; this reference skipped it
                        // while that was the engine's rule).
                        if (x[flat] > best || (float.IsNaN(x[flat]) && !float.IsNaN(best))) { best = x[flat]; bi = flat; }
                    }
                    Assert.True(best.Equals(r[o * inner + j]), $"max[{o},{j}] at DOP {dop}: {r[o * inner + j]} vs {best}");
                    Assert.Equal(bi, idx[o * inner + j]);
                }
        }
    }
    // A rank-one mean is a last-axis mean, so it takes the same fixed tree on every instruction set: the tree pairs
    // 2^30 with -2^30 before the 1 is added, so the sum is 1 (index order loses the 1 to 2^30's rounding and gives 0).
    [Fact]
    public void RankOneMean_UsesTheFixedTree_OnEveryInstructionSet()
    {
        var engine = new CpuEngine();
        var xf = new Tensor<float>(new float[] { 1 << 30, 1, 0, 0, -(1 << 30), 0, 0, 0 }, new[] { 8 });
        Assert.Equal(0.125f, engine.ReduceMean(xf, new[] { 0 }, keepDims: false).ToArray()[0]);
        var xd = new Tensor<double>(new double[] { 1e300, 1, 0, 0, -1e300, 0, 0, 0 }, new[] { 8 });
        Assert.Equal(0.125, engine.ReduceMean(xd, new[] { 0 }, keepDims: false).ToArray()[0]);
    }

    // The tree adds like-signed pairs first, so finite rows that cancel would overflow to +inf and -inf and give NaN;
    // they must sum to their true total, 0, as a plain index-order sum does. A genuine infinity still propagates.
    [Fact]
    public void FiniteRowsThatCancel_DoNotOverflowToNaN()
    {
        var engine = new CpuEngine();
        float m = float.MaxValue;
        var xf = new Tensor<float>(new[] { m, -m, 0, 0, m, -m, 0, 0 }, new[] { 1, 8 });
        Assert.Equal(0f, engine.ReduceSum(xf, new[] { 1 }).ToArray()[0]);
        Assert.Equal(0f, engine.ReduceMean(xf, new[] { 1 }, keepDims: false).ToArray()[0]);
        double d = double.MaxValue;
        var xd = new Tensor<double>(new[] { d, -d, d, -d }, new[] { 1, 4 });
        Assert.Equal(0.0, engine.ReduceSum(xd, new[] { 1 }).ToArray()[0]);
        var inf = new Tensor<float>(new[] { m, -m, 0, 0, float.PositiveInfinity, -m, 0, 0 }, new[] { 1, 8 });
        Assert.Equal(float.PositiveInfinity, engine.ReduceSum(inf, new[] { 1 }).ToArray()[0]);

        // In the 256-element group path a float partial adds four values: x[256] + x[320] = M + M overflows before it
        // is widened, unless the group is redone in double. Also through a long row's parallel segments.
        foreach (int length in new[] { 512, 131072 })
        {
            var row = new float[length];
            row[0] = -m; row[256] = m; row[320] = m; row[384] = -m;
            var xr = new Tensor<float>(row, new[] { 1, length });
            Assert.Equal(0f, engine.ReduceSum(xr, new[] { 1 }).ToArray()[0]);
            Assert.Equal(0f, engine.ReduceMean(xr, new[] { 1 }, keepDims: false).ToArray()[0]);
            var row1 = new Tensor<float>(row, new[] { length });
            Assert.Equal(0f, engine.ReduceMean(row1, new[] { 0 }, keepDims: false).ToArray()[0]);
        }

        // The double retry keeps the low bits that decide its rounding: the exact sum rounds to MaxValue, not +inf.
        var xc = new Tensor<double>(new[] { d, Math.Pow(2, 970), -Math.Pow(2, 969), 0 }, new[] { 1, 4 });
        Assert.Equal(double.MaxValue, engine.ReduceSum(xc, new[] { 1 }).ToArray()[0]);
    }

    // Rows longer than SimdKernels.FixedTreeSegment are summed as (row, segment) blocks in parallel and added per row
    // in order: the same bits as SimdKernels.FixedTreeSum on one thread, for a row sum, a last-axis mean and a rank-one
    // mean, at any thread count (a [1, 16M] row used to run on one thread).
    [Theory]
    [InlineData(1, 3 * 65536 + 100)]
    [InlineData(3, 65537)]
    [InlineData(40, 2 * 65536)]
    public unsafe void LongRows_SumInFixedSegments_BitIdenticalAtAnyThreadCount(int rows, int cols)
    {
        var engine = new CpuEngine();
        var xf = Filled<float>(21, rows, cols);
        var xd = Filled<double>(22, rows, cols);
        var sf = AtDop(16, () => engine.ReduceSum(xf, new[] { 1 }));
        AssertBitIdentical(AtDop(1, () => engine.ReduceSum(xf, new[] { 1 })), sf, "float long-row sum");
        AssertBitIdentical(AtDop(1, () => engine.ReduceSum(xd, new[] { 1 })), AtDop(16, () => engine.ReduceSum(xd, new[] { 1 })), "double long-row sum");
        var mf = AtDop(16, () => engine.ReduceMean(xf, new[] { 1 }, keepDims: false));
        AssertBitIdentical(AtDop(1, () => engine.ReduceMean(xf, new[] { 1 }, keepDims: false)), mf, "float long-row mean");
        for (int r = 0; r < rows; r++)
        {
            float ef;
            fixed (float* p = Row(xf, r * cols, cols)) ef = SimdKernels.FixedTreeSum(p, cols);
            Assert.Equal(TestHelpers.MathCompat.SingleToInt32Bits(ef), TestHelpers.MathCompat.SingleToInt32Bits(sf[r]));
            Assert.Equal(TestHelpers.MathCompat.SingleToInt32Bits(ef * (1.0f / cols)), TestHelpers.MathCompat.SingleToInt32Bits(mf[r]));
        }
        if (rows == 1)
        {
            var flat = xf.Reshape(cols);
            var m1 = AtDop(1, () => engine.ReduceMean(flat, new[] { 0 }, keepDims: false));
            var m16 = AtDop(16, () => engine.ReduceMean(flat, new[] { 0 }, keepDims: false));
            Assert.Equal(sf[0] / cols, m1[0]);
            Assert.Equal(sf[0] / cols, m16[0]);
        }
    }

    // A long row's maximum is taken per segment in parallel and the segment maxima combined by the scan's rule, which is
    // the whole-row scan bit for bit: the first NaN with its payload, else the first of equal maxima (-0 before +0).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LongRows_Max_IsTheWholeRowScan(bool withNaN)
    {
        var engine = new CpuEngine();
        int n = 200_000;
        var x = new float[2 * n];
        for (int i = 0; i < x.Length; i++) x[i] = -1f - (i % 97);
        x[70_000] = -0f; x[140_000] = 0f;               // row 0: a zero maximum, -0 first
        x[n + 150_000] = 5f; x[n + 80_000] = 5f;         // row 1: a tied maximum
        if (withNaN)
        {
            x[130_000] = TestHelpers.MathCompat.Int32BitsToSingle(unchecked((int)0xFFC00123));
            x[100_000] = TestHelpers.MathCompat.Int32BitsToSingle(0x7FC00456);   // the first NaN of row 0
        }
        var t = new Tensor<float>(x, new[] { 2, n });
        foreach (int dop in new[] { 1, 16 })
        {
            var r = AtDop(dop, () => engine.ReduceMax(t, new[] { 1 }, keepDims: false));
            for (int row = 0; row < 2; row++)
            {
                float held = float.NegativeInfinity;
                for (int i = 0; i < n; i++)
                {
                    float v = x[row * n + i];
                    if (v > held || (float.IsNaN(v) && !float.IsNaN(held))) held = v;
                }
                Assert.Equal(TestHelpers.MathCompat.SingleToInt32Bits(held), TestHelpers.MathCompat.SingleToInt32Bits(r[row]));
            }
        }
    }

    // A values-only max over a leading axis scans each column in registers; its values are the indexed path's bit for
    // bit (NaN first and kept, ties and -0/+0 keep the first) at any thread count.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void ReduceMaxValuesOnly_LeadingAxis_EqualsTheIndexedValues(int axis)
    {
        var engine = new CpuEngine();
        var x = Filled<float>(9, 7, 300, 70);
        for (int i = 0; i < x.Length; i += 41) x[i] = float.NaN;
        for (int i = 5; i < x.Length; i += 59) x[i] = 2.0f;
        for (int i = 0; i < 70; i++) { x[i] = -0f; x[70 + i] = 0f; x[140 + i] = -0f; }
        var xd = Filled<double>(10, 7, 300, 70);
        for (int i = 0; i < xd.Length; i += 43) xd[i] = double.NaN;
        foreach (int dop in new[] { 1, 16 })
        {
            var v = AtDop(dop, () => engine.ReduceMax(x, new[] { axis }, keepDims: false));
            var withIdx = AtDop(dop, () => engine.ReduceMax(x, new[] { axis }, false, out _));
            Assert.Equal(withIdx._shape, v._shape);
            for (int i = 0; i < v.Length; i++)
                Assert.True(TestHelpers.MathCompat.SingleToInt32Bits(withIdx[i]) == TestHelpers.MathCompat.SingleToInt32Bits(v[i]), $"float max[{i}] at DOP {dop}: {v[i]} vs {withIdx[i]}");
            var vd = AtDop(dop, () => engine.ReduceMax(xd, new[] { axis }, keepDims: true));
            var withIdxD = AtDop(dop, () => engine.ReduceMax(xd, new[] { axis }, true, out _));
            Assert.Equal(withIdxD._shape, vd._shape);
            for (int i = 0; i < vd.Length; i++)
                Assert.True(BitConverter.DoubleToInt64Bits(withIdxD[i]) == BitConverter.DoubleToInt64Bits(vd[i]), $"double max[{i}] at DOP {dop}");
        }
    }

    // A float full sum and mean take chunks fixed by the length at every thread count: one thread used to sum the whole
    // array in another split, so TensorSum changed with MaxDegreeOfParallelism.
    [Fact]
    public void FullSumAndMean_SameBitsAtAnyThreadCount()
    {
        var engine = new CpuEngine();
        var x = Filled<float>(33, 1003, 1001);
        float Sum(int dop) => AtDop(dop, () => new Tensor<float>(new[] { engine.TensorSum(x) }, new[] { 1 }))[0];
        float Mean(int dop) => AtDop(dop, () => new Tensor<float>(new[] { engine.TensorMean(x) }, new[] { 1 }))[0];
        float MeanAll(int dop) => AtDop(dop, () => engine.ReduceMean(x, new[] { 0, 1 }, keepDims: false))[0];
        Assert.Equal(TestHelpers.MathCompat.SingleToInt32Bits(Sum(1)), TestHelpers.MathCompat.SingleToInt32Bits(Sum(16)));
        Assert.Equal(TestHelpers.MathCompat.SingleToInt32Bits(Mean(1)), TestHelpers.MathCompat.SingleToInt32Bits(Mean(16)));
        Assert.Equal(TestHelpers.MathCompat.SingleToInt32Bits(Mean(1)), TestHelpers.MathCompat.SingleToInt32Bits(MeanAll(16)));
    }
}
