// Copyright (c) CrowdTrainer LLC. All rights reserved.

#nullable enable

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Host-side checks of the HIP matrix-core work (#1747 steps B-F): the kernel-source catalog the offline gate dumps, the
/// tuned GEMM's launch planning and tile swizzles, the low-precision numeric contract, and architecture support.
/// Device compilation (clang, every gate target) and lane-level execution of the kernels against the same contract run
/// in hip-offline-compile.yml (scripts/ci/check-hip-kernels-offline.py, scripts/ci/hip-emu); no AMD hardware runs here.
/// </summary>
public sealed class HipMatrixCoreTests
{
    // ---- step B: the catalog covers every module the backend compiles -------------------------------------------

    [Fact]
    public void Catalog_ListsEveryModuleTheBackendCompiles()
    {
        var catalog = HipBackend.EnumerateKernelSources("gfx942").Select(e => e.Module).ToList();
        Assert.Equal(catalog.Count, catalog.Distinct(StringComparer.Ordinal).Count());

        string hipDir = Path.Combine(RepoRoot(), "src", "AiDotNet.Tensors", "Engines", "DirectGpu", "HIP");
        var named = new SortedSet<string>(StringComparer.Ordinal);
        foreach (string file in Directory.GetFiles(hipDir, "HipBackend*.cs"))
        {
            string text = File.ReadAllText(file);
            // CompileKernelModule(<source>, "<module>", ref ...) and CompileWinogradModule(<group>, "<module>", ...).
            foreach (Match m in Regex.Matches(text, @"Compile(?:KernelModule|WinogradModule)\(\s*[^;]*?,\s*""([A-Za-z0-9_]+)""\s*,", RegexOptions.Singleline))
                named.Add(m.Groups[1].Value);
        }

        Assert.NotEmpty(named);
        var missing = named.Where(n => !catalog.Contains(n)).ToList();
        Assert.True(missing.Count == 0, "modules compiled but not in HipBackend.EnumerateKernelSources: " + string.Join(", ", missing));
        foreach (string module in new[] { HipMfmaTunedKernel.ModuleName, HipMfmaMxKernel.ModuleName, HipWmmaKernel.ModuleName,
                     HipMatrixCoreMoeAttentionKernels.ModuleName, "knowledge_distillation" })
            Assert.Contains(module, catalog);
    }

    [Fact]
    public void Catalog_SourcesAreWhatHiprtcReceives()
    {
        foreach (var entry in HipBackend.EnumerateKernelSources("gfx950"))
        {
            // Prepare() adds the compatibility preamble; the gate compiles exactly this text and checks that every
            // listed kernel is defined in the compiled module (names may be macro-built, so not checked as text here).
            Assert.Contains("#define __shfl_down_sync", entry.Source);
            Assert.Contains("__global__", entry.Source);
        }
    }

    // ---- step D: plan, split-K, swizzles ------------------------------------------------------------------------

    public static IEnumerable<object[]> Shapes()
    {
        int[] sizes = { 1, 2, 31, 63, 64, 65, 127, 128, 129, 300, 1000, 4097 };
        foreach (int m in sizes)
            foreach (int n in new[] { 1, 64, 129, 1000 })
                foreach (int k in new[] { 1, 15, 16, 17, 64, 100, 1024, 8191 })
                    yield return new object[] { m, n, k };
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void Plan_CoversKOnceWithNonEmptyAlignedSplits(int m, int n, int k)
    {
        foreach (MatrixCoreGemmInput input in Enum.GetValues(typeof(MatrixCoreGemmInput)))
            foreach (int cus in new[] { 1, 38, 104, 228, 304 })
            {
                var plan = HipMfmaTunedKernel.Plan(input, m, n, k, cus);
                int bk = HipMfmaTunedKernel.KTile(input);
                Assert.True(plan.Tile is 64 or 128);
                Assert.Equal((m + plan.Tile - 1) / plan.Tile, plan.TilesM);
                Assert.Equal((n + plan.Tile - 1) / plan.Tile, plan.TilesN);
                Assert.Equal(0, plan.KChunk % bk);
                Assert.InRange(plan.Splits, 1, HipMfmaTunedKernel.MaxSplits);
                Assert.True((long)plan.Splits * plan.KChunk >= k, "splits do not cover K");
                Assert.True((long)(plan.Splits - 1) * plan.KChunk < k, "a split is empty");
                Assert.Equal(HipMfmaTunedKernel.KernelName(input, plan.Tile), plan.Kernel);
                Assert.Contains(plan.Kernel, HipMfmaTunedKernel.GetKernelNames());
            }
    }

    [Fact]
    public void Plan_TiersBySize()
    {
        Assert.Equal(128, HipMfmaTunedKernel.Plan(MatrixCoreGemmInput.Float32, 8192, 8192, 4096, 304).Tile);
        var small = HipMfmaTunedKernel.Plan(MatrixCoreGemmInput.Float16, 256, 256, 8192, 304);
        Assert.Equal(64, small.Tile);
        Assert.True(small.Splits > 1, "a deep, narrow GEMM on a wide GPU splits K");
        Assert.Equal(1, HipMfmaTunedKernel.Plan(MatrixCoreGemmInput.Float32, 256, 256, 64, 304).Splits);
    }

    [Fact]
    public void XcdSwizzle_IsABijection()
    {
        foreach (int xcd in new[] { 1, 2, 4, 6, 8 })
            for (int total = 1; total <= 300; total++)
            {
                var seen = new bool[total];
                for (int pid = 0; pid < total; pid++)
                {
                    int mapped = HipMfmaTunedKernel.XcdSwizzle(pid, total, xcd);
                    Assert.InRange(mapped, 0, total - 1);
                    Assert.False(seen[mapped], $"total {total}, xcd {xcd}: {mapped} twice");
                    seen[mapped] = true;
                }
            }
    }

    [Fact]
    public void XcdSwizzle_GivesEachXcdAContiguousRange()
    {
        const int total = 100, xcds = 8;
        for (int x = 0; x < xcds; x++)
        {
            var mine = Enumerable.Range(0, total).Where(p => p % xcds == x).Select(p => HipMfmaTunedKernel.XcdSwizzle(p, total, xcds)).ToList();
            Assert.Equal(Enumerable.Range(mine.Min(), mine.Count), mine);
        }
    }

    [Fact]
    public void GroupTile_IsABijection()
    {
        foreach (int tm in new[] { 1, 3, 8, 9, 17 })
            foreach (int tn in new[] { 1, 2, 5, 16 })
            {
                var seen = new HashSet<(int, int)>();
                for (int pid = 0; pid < tm * tn; pid++)
                {
                    var t = HipMfmaTunedKernel.GroupTile(pid, tm, tn);
                    Assert.InRange(t.Tm, 0, tm - 1);
                    Assert.InRange(t.Tn, 0, tn - 1);
                    Assert.True(seen.Add((t.Tm, t.Tn)));
                }
            }
    }

    [Theory]
    [InlineData("gfx942", 304, 8)]
    [InlineData("gfx942", 228, 6)]
    [InlineData("gfx942", 38, 1)]
    [InlineData("gfx942", 100, 1)]
    [InlineData("gfx950", 256, 8)]
    [InlineData("gfx950", 32, 1)]
    [InlineData("gfx90a", 104, 1)]
    public void XcdCount_FollowsCusPerXcd(string target, int cus, int expected)
        => Assert.Equal(expected, HipMfmaTunedKernel.XcdCount(target, cus));

    [Fact]
    public void TunedSource_SwizzleMatchesTheHostMirror()
    {
        // The host mirrors (tested above) must be the kernel's formulas.
        string source = HipMfmaTunedKernel.GetSource();
        Assert.Contains("return xcd < tall ? xcd * per + local : tall * per + (xcd - tall) * (per - 1) + local;", source);
        Assert.Contains("*tm = firstM + (pid % inGroup) % rows;", source);
        Assert.Contains("*tn = (pid % inGroup) / rows;", source);
        Assert.Contains("#define TG_GROUP_M 8", source);
        // The swizzle runs over the linear id of the whole (tiles x splits) grid, as WorkgroupTile mirrors.
        Assert.Contains("const int mapped = aidn_tg_xcd_swizzle((int)blockIdx.y * tilesTotal + (int)blockIdx.x, tilesTotal * (int)gridDim.y, numXcd);", source);
        Assert.Contains("const int splitIdx = mapped / tilesTotal;", source);
        Assert.Contains("aidn_tg_tile(mapped % tilesTotal, tilesM, tilesN, &tm, &tn);", source);
        Assert.Contains("const int kBegin = splitIdx * kChunk;", source);
        Assert.Contains("if (split) W[(long long)splitIdx * M * N + o] = v;", source);
        Assert.DoesNotContain("atomic", source);
    }

    [Fact]
    public void WorkgroupTile_IsABijectionOverTilesAndSplits()
    {
        foreach (var (tm, tn) in new[] { (1, 1), (3, 5), (9, 2), (17, 11) })
            foreach (int splits in new[] { 1, 2, 3, 7 })
                foreach (int xcds in new[] { 1, 4, 8 })
                {
                    var seen = new HashSet<(int, int, int)>();
                    for (int by = 0; by < splits; by++)
                        for (int bx = 0; bx < tm * tn; bx++)
                        {
                            var t = HipMfmaTunedKernel.WorkgroupTile(bx, by, tm, tn, splits, xcds);
                            Assert.InRange(t.Split, 0, splits - 1);
                            Assert.InRange(t.Tm, 0, tm - 1);
                            Assert.InRange(t.Tn, 0, tn - 1);
                            Assert.True(seen.Add(t), $"duplicate {t} at ({bx}, {by}) {tm}x{tn} splits {splits} xcds {xcds}");
                        }

                    Assert.Equal(tm * tn * splits, seen.Count);
                }
    }

    [Fact]
    public void WorkgroupTile_SpreadsEverySplitOverTheXcds()
    {
        // Grid y used to be ignored: with tiles < XCDs every split's tiles landed on the same few XCDs. The XCD of a
        // workgroup is its linear id mod XCDs; each XCD must now get a contiguous run of the (split, tile) order.
        const int tm = 1, tn = 3, splits = 8, xcds = 8;
        for (int x = 0; x < xcds; x++)
        {
            var mine = new List<int>();
            for (int linear = x; linear < tm * tn * splits; linear += xcds)
            {
                var t = HipMfmaTunedKernel.WorkgroupTile(linear % (tm * tn), linear / (tm * tn), tm, tn, splits, xcds);
                mine.Add(t.Split * tm * tn + t.Tm * tn + t.Tn);
            }

            Assert.Equal(Enumerable.Range(mine.Min(), mine.Count), mine.OrderBy(v => v));
        }
    }

    [Fact]
    public void MatrixCoreSources_UseFixedWidth64BitTypes()
    {
        // HIP on Windows compiles device code LLP64 (32-bit long); a bare `long` changes meaning there. The offline
        // gate's host data-model pass catches codegen differences; this pins the sources themselves.
        var bareLong = new Regex(@"(?<!long\s)\blong\b(?!\s+long)");
        foreach (var (name, source) in new[]
        {
            ("tuned", HipMfmaTunedKernel.GetSource()), ("mx", HipMfmaMxKernel.GetSource()),
            ("wmma", HipWmmaKernel.GetSource()), ("moe/attention", HipMatrixCoreMoeAttentionKernels.GetSource()),
        })
        {
            var code = string.Join("\n", source.Split('\n').Select(l => l.Contains("//") ? l.Substring(0, l.IndexOf("//", StringComparison.Ordinal)) : l));
            Assert.False(bareLong.IsMatch(code), $"{name}: bare long at '{bareLong.Match(code).Value}' near index {bareLong.Match(code).Index}");
        }
    }

    // ---- step C: numeric contract ------------------------------------------------------------------------------

    [Theory]
    [InlineData(0x7E, 448.0)]
    [InlineData(0x01, 0.001953125)]          // 2^-9, smallest subnormal
    [InlineData(0x08, 0.015625)]             // 2^-6, smallest normal
    [InlineData(0x38, 1.0)]
    [InlineData(0xB8, -1.0)]
    public void Fp8Fn_Decodes(int code, double expected)
        => Assert.Equal(expected, HipMatrixCoreNumerics.DecodeFp8((byte)code, Fp8E4M3Format.Fn));

    [Theory]
    [InlineData(0x7F, 240.0)]
    [InlineData(0x01, 0.0009765625)]         // 2^-10
    [InlineData(0x40, 1.0)]
    [InlineData(0xC0, -1.0)]
    [InlineData(0x00, 0.0)]
    public void Fp8Fnuz_Decodes(int code, double expected)
        => Assert.Equal(expected, HipMatrixCoreNumerics.DecodeFp8((byte)code, Fp8E4M3Format.Fnuz));

    [Fact]
    public void Fp8_NaNCodesAndNativeFormats()
    {
        Assert.True(double.IsNaN(HipMatrixCoreNumerics.DecodeFp8(0x80, Fp8E4M3Format.Fnuz)));
        Assert.True(double.IsNaN(HipMatrixCoreNumerics.DecodeFp8(0x7F, Fp8E4M3Format.Fn)));
        Assert.True(double.IsNaN(HipMatrixCoreNumerics.DecodeFp8(0xFF, Fp8E4M3Format.Fn)));
        Assert.Equal(Fp8E4M3Format.Fnuz, HipMatrixCoreNumerics.NativeFp8Format("gfx942"));
        Assert.Equal(Fp8E4M3Format.Fn, HipMatrixCoreNumerics.NativeFp8Format("gfx950"));
        Assert.Null(HipMatrixCoreNumerics.NativeFp8Format("gfx90a"));
    }

    [Theory]
    [InlineData((int)Fp8E4M3Format.Fn)]
    [InlineData((int)Fp8E4M3Format.Fnuz)]
    public void Fp8_EveryFiniteCodeRoundTrips(int formatCode)
    {
        var format = (Fp8E4M3Format)formatCode;
        for (int c = 0; c < 256; c++)
        {
            double v = HipMatrixCoreNumerics.DecodeFp8((byte)c, format);
            if (double.IsNaN(v)) continue;
            Assert.Equal(v, HipMatrixCoreNumerics.DecodeFp8(HipMatrixCoreNumerics.EncodeFp8((float)v, format), format));
        }
    }

    [Fact]
    public void Fp8_RoundsToNearestEvenAndSaturates()
    {
        // 1.0625 is halfway between 1.0 (mantissa 000) and 1.125 (001): ties to even.
        Assert.Equal(1.0, HipMatrixCoreNumerics.DecodeFp8(HipMatrixCoreNumerics.EncodeFp8(1.0625f, Fp8E4M3Format.Fn), Fp8E4M3Format.Fn));
        // 1.1875 is halfway between 1.125 (001) and 1.25 (010).
        Assert.Equal(1.25, HipMatrixCoreNumerics.DecodeFp8(HipMatrixCoreNumerics.EncodeFp8(1.1875f, Fp8E4M3Format.Fn), Fp8E4M3Format.Fn));
        Assert.Equal(448.0, HipMatrixCoreNumerics.DecodeFp8(HipMatrixCoreNumerics.EncodeFp8(1e6f, Fp8E4M3Format.Fn), Fp8E4M3Format.Fn));
        Assert.Equal(-240.0, HipMatrixCoreNumerics.DecodeFp8(HipMatrixCoreNumerics.EncodeFp8(float.NegativeInfinity, Fp8E4M3Format.Fnuz), Fp8E4M3Format.Fnuz));
        Assert.Equal(0x00, HipMatrixCoreNumerics.EncodeFp8(-1e-9f, Fp8E4M3Format.Fnuz));   // FNUZ has no -0
        Assert.Equal(0x80, HipMatrixCoreNumerics.EncodeFp8(-1e-9f, Fp8E4M3Format.Fn));
    }

    [Fact]
    public void Mx_ElementValueSets()
    {
        var e2m1 = Enumerable.Range(0, 8).Select(c => HipMatrixCoreNumerics.DecodeMx((uint)c, MxElementFormat.E2M1)).ToArray();
        Assert.Equal(new[] { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 }, e2m1);
        Assert.Equal(7.5, HipMatrixCoreNumerics.DecodeMx(0x1F, MxElementFormat.E2M3));
        Assert.Equal(28.0, HipMatrixCoreNumerics.DecodeMx(0x1F, MxElementFormat.E3M2));
        Assert.Equal(57344.0, HipMatrixCoreNumerics.DecodeMx(0x7B, MxElementFormat.E5M2));
        Assert.True(double.IsPositiveInfinity(HipMatrixCoreNumerics.DecodeMx(0x7C, MxElementFormat.E5M2)));
        Assert.Equal(-6.0, HipMatrixCoreNumerics.DecodeMx(0xF, MxElementFormat.E2M1));
        Assert.Equal(1.0, HipMatrixCoreNumerics.DecodeE8M0(127));
        Assert.Equal(Math.Pow(2, -127), HipMatrixCoreNumerics.DecodeE8M0(0));
        Assert.True(double.IsNaN(HipMatrixCoreNumerics.DecodeE8M0(255)));
        Assert.Equal(6.0, HipMatrixCoreNumerics.DecodeMx(HipMatrixCoreNumerics.EncodeMx(100.0, MxElementFormat.E2M1), MxElementFormat.E2M1));
        Assert.Equal(2.0, HipMatrixCoreNumerics.DecodeMx(HipMatrixCoreNumerics.EncodeMx(2.5, MxElementFormat.E2M1), MxElementFormat.E2M1));
        Assert.Equal(4.0, HipMatrixCoreNumerics.DecodeMx(HipMatrixCoreNumerics.EncodeMx(3.5, MxElementFormat.E2M1), MxElementFormat.E2M1));
    }

    [Theory]
    [InlineData((int)MxElementFormat.E4M3)]
    [InlineData((int)MxElementFormat.E5M2)]
    [InlineData((int)MxElementFormat.E2M3)]
    [InlineData((int)MxElementFormat.E3M2)]
    [InlineData((int)MxElementFormat.E2M1)]
    public void Mx_PackUnpackWithinHalfAStep(int formatCode)
    {
        var format = (MxElementFormat)formatCode;
        const int rows = 3, k = 96;
        var rng = new Random(1747 + (int)format);
        var values = new float[rows * k];
        for (int i = 0; i < values.Length; i++) values[i] = (float)((rng.NextDouble() * 2 - 1) * Math.Pow(2, rng.Next(-6, 7)));
        values[5] = 0f;
        for (int j = 32; j < 64; j++) values[k + j] = 0f;   // an all-zero block
        var (words, scales) = HipMatrixCoreNumerics.PackMx(values, rows, k, format);
        Assert.Equal(rows * k * HipMatrixCoreNumerics.MxBits(format) / 32, words.Length);
        Assert.Equal(127, scales[1 * 3 + 1]);
        int mantissa = format switch { MxElementFormat.E4M3 or MxElementFormat.E2M3 => 3, MxElementFormat.E2M1 => 1, _ => 2 };
        double maxFinite = Enumerable.Range(0, 1 << HipMatrixCoreNumerics.MxBits(format))
            .Select(c => HipMatrixCoreNumerics.DecodeMx((uint)c, format)).Where(v => !double.IsNaN(v) && !double.IsInfinity(v)).Max();
        for (int r = 0; r < rows; r++)
            for (int blk = 0; blk < k / 32; blk++)
            {
                double amax = 0;
                for (int j = 0; j < 32; j++) amax = Math.Max(amax, Math.Abs(values[r * k + blk * 32 + j]));
                double scale = HipMatrixCoreNumerics.DecodeE8M0(scales[r * (k / 32) + blk]);
                for (int j = 0; j < 32; j++)
                {
                    double x = values[r * k + blk * 32 + j];
                    double q = HipMatrixCoreNumerics.UnpackMx(words, scales, k, format, r, blk * 32 + j);
                    // The block's largest element sits in the format's top binade, whose step is <= amax * 2^-mantissa;
                    // rounding to nearest is within half of it (smaller binades have smaller steps). Past the largest
                    // finite element the value saturates (OCP MX), which adds the overshoot.
                    double overshoot = Math.Max(0, Math.Abs(x) - maxFinite * scale);
                    Assert.True(Math.Abs(q - x) <= amax * Math.Pow(2, -mantissa) / 2 * 1.0000001 + overshoot + 1e-30,
                        $"{format} r{r} k{blk * 32 + j}: {x} -> {q}");
                    Assert.True(Math.Abs(q) <= Math.Abs(x) + 1e-30 || Math.Abs(q - x) <= amax * Math.Pow(2, -mantissa) / 2 * 1.0000001,
                        "saturation never rounds outward past the value");
                }
            }
    }

    [Fact]
    public void Bf16_RoundsToNearestEven()
    {
        Assert.Equal(0x3F80, HipMatrixCoreNumerics.EncodeBf16(1f + MathF(-8)));             // tie -> even (1.0)
        Assert.Equal(0x3F82, HipMatrixCoreNumerics.EncodeBf16(1f + 3 * MathF(-8)));         // tie -> even (1 + 2^-6)
        Assert.Equal(0x3F81, HipMatrixCoreNumerics.EncodeBf16(1f + MathF(-8) + MathF(-12))); // above the tie
        Assert.Equal(1f, HipMatrixCoreNumerics.DecodeBf16(0x3F80));
    }

    private static float MathF(int exp) => (float)Math.Pow(2, exp);

    [Fact]
    public void ReferenceGemm_BoundIsTheFp32DotProductBound()
    {
        var c0 = new float[] { 2f };
        var (reference, bound) = HipMatrixCoreNumerics.ReferenceGemm(1, 1, 3, (i, k) => k + 1, (k, j) => -1.0, 0.5f, 2f, c0);
        Assert.Equal(0.5 * -6 + 4, reference[0]);
        Assert.Equal((3 + 2) * Math.Pow(2, -24) * (0.5 * 6 + 4), bound[0], 15);
        // beta == 0 never reads C0.
        var (r0, _) = HipMatrixCoreNumerics.ReferenceGemm(1, 1, 1, (i, k) => 1, (k, j) => 1, 1f, 0f, new[] { float.NaN });
        Assert.Equal(1.0, r0[0]);
    }

    [Fact]
    public void Denormals_FlushOnlyOnGfx90aSixteenBitMfma()
    {
        foreach (var target in new[] { "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1201" })
            foreach (MatrixCoreGemmInput input in Enum.GetValues(typeof(MatrixCoreGemmInput)))
                Assert.Equal(target == "gfx90a" && input is MatrixCoreGemmInput.Float16 or MatrixCoreGemmInput.BFloat16,
                    HipMatrixCoreNumerics.FlushesDenormals(target, input));

        // The flushing reference: a subnormal FP16 input counts as zero, and the bound admits an FP32 result below 2^-126.
        double sub = Math.Pow(2, -20);
        var (kept, keptBound) = HipMatrixCoreNumerics.ReferenceGemm(1, 1, 2, (i, k) => k == 0 ? sub : 1.0, (k, j) => 1024.0, 1f, 0f, new float[1]);
        var (flushed, flushedBound) = HipMatrixCoreNumerics.ReferenceGemm(1, 1, 2, (i, k) => k == 0 ? sub : 1.0, (k, j) => 1024.0, 1f, 0f,
            new float[1], MatrixCoreGemmInput.Float16);
        Assert.Equal(1024.0 + sub * 1024, kept[0]);
        Assert.Equal(1024.0, flushed[0]);
        Assert.Equal(keptBound[0] - 1024.0 * sub * (2 + 2) * Math.Pow(2, -24) + Math.Pow(2, -126), flushedBound[0], 12);
    }

    public static IEnumerable<object[]> ExactCases()
    {
        // (input, value, exact?)  FP16: max 65504, min subnormal 2^-24.  BF16: 8 bits of precision.
        yield return new object[] { (int)MatrixCoreGemmInput.Float16, 65504f, true };
        yield return new object[] { (int)MatrixCoreGemmInput.Float16, 65520f, false };
        yield return new object[] { (int)MatrixCoreGemmInput.Float16, (float)Math.Pow(2, -24), true };
        yield return new object[] { (int)MatrixCoreGemmInput.Float16, (float)Math.Pow(2, -25), false };
        yield return new object[] { (int)MatrixCoreGemmInput.Float16, 1f + (float)Math.Pow(2, -10), true };
        yield return new object[] { (int)MatrixCoreGemmInput.Float16, 1f + (float)Math.Pow(2, -11), false };
        yield return new object[] { (int)MatrixCoreGemmInput.BFloat16, 1f + (float)Math.Pow(2, -7), true };
        yield return new object[] { (int)MatrixCoreGemmInput.BFloat16, 1f + (float)Math.Pow(2, -8), false };
        yield return new object[] { (int)MatrixCoreGemmInput.BFloat16, float.MaxValue, false };
        yield return new object[] { (int)MatrixCoreGemmInput.BFloat16, float.NaN, false };
        yield return new object[] { (int)MatrixCoreGemmInput.BFloat16, float.PositiveInfinity, false };
    }

    [Theory]
    [MemberData(nameof(ExactCases))]
    public void TryEncodeExact_AcceptsExactlyTheRepresentableValues(int inputCode, float value, bool exact)
    {
        var input = (MatrixCoreGemmInput)inputCode;
        Assert.Equal(exact, HipMatrixCoreNumerics.TryEncodeExact(value, input, Fp8E4M3Format.Fn, allowSubnormal: true, out uint code));
        if (exact)
        {
            double decoded = input == MatrixCoreGemmInput.BFloat16
                ? HipMatrixCoreNumerics.DecodeBf16((ushort)code)
                : HalfBits((ushort)code);
            Assert.Equal((double)value, decoded);
        }
    }

    private static double HalfBits(ushort bits)
    {
        int e = (bits >> 10) & 31, m = bits & 1023;
        double v = e == 0 ? m * Math.Pow(2, -24) : (1024 + m) * Math.Pow(2, e - 25);
        return (bits & 0x8000) != 0 ? -v : v;
    }

    [Theory]
    [InlineData((int)Fp8E4M3Format.Fn)]
    [InlineData((int)Fp8E4M3Format.Fnuz)]
    public void TryEncodeExact_Fp8AgreesWithTheDecoderOnEveryCode(int formatCode)
    {
        var format = (Fp8E4M3Format)formatCode;
        for (int c = 0; c < 256; c++)
        {
            double v = HipMatrixCoreNumerics.DecodeFp8((byte)c, format);
            if (double.IsNaN(v)) continue;
            Assert.True(HipMatrixCoreNumerics.TryEncodeExact((float)v, MatrixCoreGemmInput.Float8E4M3, format, true, out uint code), $"{format} {c:X2}");
            Assert.Equal(v, HipMatrixCoreNumerics.DecodeFp8((byte)code, format));
            // Halfway to the next code up is never exact.
            double next = HipMatrixCoreNumerics.DecodeFp8((byte)(c + 1 & 0xFF), format);
            if (!double.IsNaN(next) && Math.Abs(next) > Math.Abs(v) && Math.Sign(next) == Math.Sign(v == 0 ? next : v))
                Assert.False(HipMatrixCoreNumerics.TryEncodeExact((float)((v + next) / 2), MatrixCoreGemmInput.Float8E4M3, format, true, out _));
        }

        // Subnormals refused when the device flushes them.
        double smallest = HipMatrixCoreNumerics.DecodeFp8(1, format);
        Assert.False(HipMatrixCoreNumerics.TryEncodeExact((float)smallest, MatrixCoreGemmInput.Float8E4M3, format, false, out _));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void TryEncodeExact_MxAgreesWithTheDecoderAndPackMx(int formatCode)
    {
        var format = (MxElementFormat)formatCode;
        int bits = HipMatrixCoreNumerics.MxBits(format);
        var finite = new List<float>();
        for (uint c = 0; c < 1u << bits; c++)
        {
            double v = HipMatrixCoreNumerics.DecodeMx(c, format);
            if (double.IsNaN(v) || double.IsInfinity(v)) continue;
            Assert.True(HipMatrixCoreNumerics.TryEncodeExact((float)v, format, out uint code), $"{format} {c}");
            Assert.Equal(v, HipMatrixCoreNumerics.DecodeMx(code, format));
            if (v != 0 || c == 0) finite.Add((float)v);   // -0 encodes as +0 here; PackMx keeps its sign
        }

        // PackMxCodes lays codes out as PackMx does: pack values whose block scale is 2^0 both ways and compare words.
        const int rows = 3, k = 64;
        var values = new float[rows * k];
        var rng = new Random(formatCode);
        float top = finite.Max();
        for (int i = 0; i < values.Length; i++) values[i] = i % 32 == 0 ? top : finite[rng.Next(finite.Count)];
        var (words, scales) = HipMatrixCoreNumerics.PackMx(values, rows, k, format);
        Assert.All(scales, s => Assert.Equal(127 + (int)Math.Floor(Math.Log(top, 2)) - HipMatrixCoreNumerics.MxEmax(format), s));
        if (scales.All(s => s == 127))
        {
            var codes = values.Select(v => { HipMatrixCoreNumerics.TryEncodeExact(v, format, out uint c); return c; }).ToArray();
            Assert.Equal(words, HipMatrixCoreNumerics.PackMxCodes(codes, rows, k, format));
        }
    }

    [Fact]
    public void TryEncodeE8M0_TakesOnlyPowersOfTwoInRange()
    {
        Assert.True(HipMatrixCoreNumerics.TryEncodeE8M0(1f, out byte one));
        Assert.Equal(127, one);
        Assert.True(HipMatrixCoreNumerics.TryEncodeE8M0((float)Math.Pow(2, -127), out byte min));
        Assert.Equal(0, min);
        Assert.True(HipMatrixCoreNumerics.TryEncodeE8M0((float)Math.Pow(2, 127), out byte max));
        Assert.Equal(254, max);
        Assert.False(HipMatrixCoreNumerics.TryEncodeE8M0(3f, out _));
        Assert.False(HipMatrixCoreNumerics.TryEncodeE8M0(0f, out _));
        Assert.False(HipMatrixCoreNumerics.TryEncodeE8M0(-2f, out _));
        Assert.False(HipMatrixCoreNumerics.TryEncodeE8M0((float)Math.Pow(2, -128), out _));
        Assert.False(HipMatrixCoreNumerics.TryEncodeE8M0(float.NaN, out _));
    }

    // ---- steps C, E, F: support by architecture ----------------------------------------------------------------

    [Theory]
    [InlineData(AmdGpuArchitecture.MI100, true, true, false, false, false, false)]
    [InlineData(AmdGpuArchitecture.MI200, true, true, true, false, false, false)]
    [InlineData(AmdGpuArchitecture.MI300, true, true, true, true, false, false)]
    [InlineData(AmdGpuArchitecture.MI350, true, true, true, true, true, false)]
    [InlineData(AmdGpuArchitecture.RDNA3, false, false, false, false, false, true)]
    [InlineData(AmdGpuArchitecture.RDNA4, false, false, false, false, false, true)]
    [InlineData(AmdGpuArchitecture.RDNA2, false, false, false, false, false, false)]
    [InlineData(AmdGpuArchitecture.GCN, false, false, false, false, false, false)]
    public void Support_FollowsTheArchitecture(AmdGpuArchitecture arch, bool f32, bool f16, bool bf16, bool fp8, bool mx, bool wmma)
    {
        Assert.Equal(f32, HipMfmaTunedKernel.Supports(arch, MatrixCoreGemmInput.Float32));
        Assert.Equal(f16, HipMfmaTunedKernel.Supports(arch, MatrixCoreGemmInput.Float16));
        Assert.Equal(bf16, HipMfmaTunedKernel.Supports(arch, MatrixCoreGemmInput.BFloat16));
        Assert.Equal(fp8, HipMfmaTunedKernel.Supports(arch, MatrixCoreGemmInput.Float8E4M3));
        Assert.Equal(mx, HipMfmaMxKernel.Supports(arch));
        Assert.Equal(wmma, HipWmmaKernel.Supports(arch));
        Assert.Equal(wmma, HipMfmaKernel.SupportsWmma(arch));
    }

    [Theory]
    [InlineData(1, "mfma_attention_fwd_d32")]
    [InlineData(32, "mfma_attention_fwd_d32")]
    [InlineData(33, "mfma_attention_fwd_d64")]
    [InlineData(96, "mfma_attention_fwd_d96")]
    [InlineData(128, "mfma_attention_fwd_d128")]
    public void AttentionKernel_ByHeadDim(int headDim, string kernel)
    {
        Assert.Equal(kernel, HipMatrixCoreMoeAttentionKernels.AttentionKernel(headDim));
        Assert.Contains(kernel, HipMatrixCoreMoeAttentionKernels.GetKernelNames());
    }

    [Fact]
    public void AttentionKernel_RejectsUnsupportedHeadDims()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => HipMatrixCoreMoeAttentionKernels.AttentionKernel(0));
        Assert.Throws<ArgumentOutOfRangeException>(() => HipMatrixCoreMoeAttentionKernels.AttentionKernel(129));
    }

    [Fact]
    public void MoeMfmaKernels_TakeTheTemplateKernelsArguments()
    {
        // The MFMA twins are launched through IMoeKernelBackend.LaunchMoeKernel with the template kernels' buffers and
        // ints, so their parameter lists must be the template's.
        string template = AiDotNet.Tensors.Engines.DirectGpu.MoeKernelTemplate.GetModuleSource(
            AiDotNet.Tensors.Engines.DirectGpu.WinogradKernelDialect.Hip);
        string mfma = HipMatrixCoreMoeAttentionKernels.GetSource();
        foreach (var (portable, twin) in new[] { ("moe_up", "moe_up_mfma"), ("moe_down", "moe_down_mfma") })
            Assert.Equal(Parameters(template, portable), Parameters(mfma, twin));
    }

    private static string Parameters(string source, string kernel)
    {
        Match m = Regex.Match(source, @"\b" + kernel + @"\(([^)]*)\)");
        Assert.True(m.Success, kernel + " not found");
        return Regex.Replace(m.Groups[1].Value, @"\s+", " ").Trim();
    }

    private static string RepoRoot()
    {
        var probe = Path.Combine("src", "AiDotNet.Tensors", "Engines", "CpuEngine.cs");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, probe)))
            dir = dir.Parent;
        return dir?.FullName ?? throw new InvalidOperationException("could not locate the repo root from " + AppContext.BaseDirectory);
    }
}
