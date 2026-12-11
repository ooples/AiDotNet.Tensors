using System;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Helpers;
using Xunit;
using Xunit.Abstractions;
using BlasManagedLib = AiDotNet.Tensors.Engines.BlasManaged.BlasManaged;

namespace AiDotNet.Tensors.Tests.Engines.BlasManaged;

/// <summary>
/// Pack buffers under a short-lived arena. A fused training step creates a fresh arena every step; a pack buffer
/// the arena drops at Dispose (too small for the cross-arena pool) was allocated again by every step's arena, so
/// GEMMs in a steady training loop kept allocating. Those buffers belong in the per-thread pool, which keeps them.
/// </summary>
[Collection("BlasManaged-Stats-Serial")]
public sealed class ArenaPackBufferTests
{
    private readonly ITestOutputHelper _output;

    public ArenaPackBufferTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void ArenaRent_LeavesBuffersItWouldDropToThePerThreadPool()
    {
        using var arena = TensorArena.Create();

        Assert.False(TensorArena.KeepsAcrossArenas<byte>(4096));
        Assert.True(ArenaIntegration.TryRentBytes(4096).IsEmpty);

        const int large = 1 << 20;
        Assert.True(TensorArena.KeepsAcrossArenas<byte>(large));
        Assert.Equal(large, ArenaIntegration.TryRentBytes(large).Length);
    }

#if NET5_0_OR_GREATER
    [Fact]
    public void GemmUnderAFreshArenaEachStep_AllocatesNoPackBuffersOnceWarm()
    {
        const int m = 64, n = 64, k = 64;
        var a = new float[m * k];
        var b = new float[k * n];
        var c = new float[m * n];
        var rng = new Random(7);
        for (int i = 0; i < a.Length; i++) a[i] = (float)rng.NextDouble();
        for (int i = 0; i < b.Length; i++) b[i] = (float)rng.NextDouble();
        void Step(bool gemm)
        {
            using var arena = TensorArena.Create();
            if (!gemm) return;
            var options = new BlasOptions<float> { PackingMode = PackingMode.ForcePackAOnly, NumThreads = 1 };
            BlasManagedLib.Gemm<float>(a, k, false, b, n, false, c, n, m, n, k, in options);
        }

        const int warm = 4, steps = 32;
        for (int i = 0; i < warm; i++) { Step(true); Step(false); }

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < steps; i++) Step(false);
        long arenaOnly = GC.GetAllocatedBytesForCurrentThread() - before;

        before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < steps; i++) Step(true);
        long withGemm = GC.GetAllocatedBytesForCurrentThread() - before;

        long gemmPerStep = (withGemm - arenaOnly) / steps;
        _output.WriteLine($"arena-only {arenaOnly / steps} B/step, with GEMM {withGemm / steps} B/step, GEMM {gemmPerStep} B/step");

        // The packed A panel alone is mc*kc floats (at least 64*64*4 = 16 KB here); a GEMM that re-allocates it each
        // step exceeds this bound many times over. What remains is per-call bookkeeping.
        Assert.True(gemmPerStep < 1024, $"GEMM allocated {gemmPerStep} B per step under a fresh arena once warm.");
    }
#endif
}
