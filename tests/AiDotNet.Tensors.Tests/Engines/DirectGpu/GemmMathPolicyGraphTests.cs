#if NETCOREAPP
using System;
using AiDotNet.Tensors.Engines.Compilation.Codegen.CudaGraph;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The fp32 GEMM math policy (<see cref="CudaDispatchPolicy.AllowTF32"/>) can change at runtime: a GEMM route is compared
/// against cuBLAS in the mode it was tuned for, and a CUDA graph that recorded TF32 GEMMs is not replayed once the
/// policy is strict FP32 (the graphed steps capture again instead).
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class GemmMathPolicyGraphTests
{
    private const int M = 128, N = 128, K = 128;

    [Theory]
    [InlineData(130500, false)]
    [InlineData(130501, true)]
    [InlineData(130600, true)]
    [InlineData(130601, false)]
    public void BlockingCaptureWorkaround_CoversAffectedCuBlasLtVersions(int version, bool affected)
        => Assert.Equal(affected, CuBlasLtMatmul.HasBlockingCaptureBug((ulong)version));

    private static CudaBackend RequireAmpereBackend()
    {
        var backend = new CudaBackend();
        if (!backend.IsAvailable || backend.GetDirectPtxRuntime().ComputeCapabilityMajor < 8)
        {
            backend.Dispose();
            Skip.If(true, "Needs a CUDA device of compute capability 8.0 or newer.");
        }
        if (!backend.IsCublasAvailable)
        {
            backend.Dispose();
            Skip.If(true, "cuBLAS could not be loaded (cublas64 or its cublasLt dependency is missing).");
        }
        return backend;
    }

    private static float[] Values(int count, int seed)
    {
        var random = new Random(seed);
        var values = new float[count];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return values;
    }

    // Runs body with TF32 allowed (or not) and determinism off on this thread, restoring both afterwards.
    private static void WithPolicy(Action body)
    {
        bool previousTf32 = CudaDispatchPolicy.AllowTF32;
        bool? previousDeterminism = BlasProvider.GetThreadLocalDeterministicMode();
        try
        {
            BlasProvider.SetThreadLocalDeterministicMode(false);
            CudaDispatchPolicy.AllowTF32 = true;
            body();
        }
        finally
        {
            CudaDispatchPolicy.AllowTF32 = previousTf32;
            BlasProvider.SetThreadLocalDeterministicMode(previousDeterminism);
        }
    }

    // The policy tests check graph retirement, not first-use behaviour (FirstGemmOfAFreshBackend_InsideACapture covers
    // that): the shape runs eagerly in each math mode first, as an inference step's warmup would, so a per-shape kernel
    // build or tuning decision cannot land inside their captures.
    private static void WarmUp(CudaBackend backend, IGpuBuffer a, IGpuBuffer b, IGpuBuffer c)
    {
        bool previous = CudaDispatchPolicy.AllowTF32;
        try
        {
            CudaDispatchPolicy.AllowTF32 = false;
            backend.Gemm(a, b, c, M, N, K);
            CudaDispatchPolicy.AllowTF32 = true;
            backend.Gemm(a, b, c, M, N, K);
            backend.Synchronize();
        }
        finally
        {
            CudaDispatchPolicy.AllowTF32 = previous;
        }
    }

    // The library itself creates the cuBLAS state before a capture begins: the first GEMM of a fresh backend, issued
    // inside a capture (through the backend's own capture and through a raw CudaGraphScope), records and replays
    // like an eager GEMM, in either math mode. It used to fail with an internal cuBLAS error (cublasCreate inside the
    // capture) and invalidate the capture.
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void FirstGemmOfAFreshBackend_InsideACapture_RecordsAndReplays(bool tf32)
    {
        bool previousTf32 = CudaDispatchPolicy.AllowTF32;
        bool? previousDeterminism = BlasProvider.GetThreadLocalDeterministicMode();
        try
        {
            BlasProvider.SetThreadLocalDeterministicMode(false);
            CudaDispatchPolicy.AllowTF32 = tf32;
            float[] hostA = Values(M * K, 1), hostB = Values(K * N, 2);
            using (var backend = RequireAmpereBackend())
            {
                using var a = backend.AllocateBuffer(hostA);
                using var b = backend.AllocateBuffer(hostB);
                using var c = backend.AllocateBuffer(M * N);
                IntPtr graph = backend.CaptureGraph(() => backend.Gemm(a, b, c, M, N, K));
                Assert.True(graph != IntPtr.Zero, "capture failed: " + ((IGpuGraphCapture)backend).LastCaptureFailure);
                try
                {
                    backend.LaunchCapturedGraph(graph);
                    float[] replayed = backend.DownloadBuffer(c);
                    using var eager = backend.AllocateBuffer(M * N);
                    backend.Gemm(a, b, eager, M, N, K);
                    AssertClose(backend.DownloadBuffer(eager), replayed);
                }
                finally
                {
                    backend.DestroyCapturedGraph(graph);
                }
            }
            using (var backend = RequireAmpereBackend())
            {
                using var a = backend.AllocateBuffer(hostA);
                using var b = backend.AllocateBuffer(hostB);
                using var c = backend.AllocateBuffer(M * N);
                using var scope = new CudaGraphScope(backend, backend.DefaultStream.Handle);
                Skip.IfNot(scope.IsSupported, "CUDA graph capture is unavailable on this driver.");
                scope.BeginCapture();
                // Dispose aborts an unfinished capture. Ending it in a finally would mask
                // the original GEMM error with CUDA_ERROR_STREAM_CAPTURE_INVALIDATED.
                backend.Gemm(a, b, c, M, N, K);
                scope.EndCapture();
                scope.Replay();
                float[] replayed = backend.DownloadBuffer(c);
                // A cold capture and the next eager call must agree even when Lt cannot
                // query its first algorithm during capture (cuBLASLt 13.5.1 to 13.6.0).
                using var eager = backend.AllocateBuffer(M * N);
                backend.Gemm(a, b, eager, M, N, K);
                AssertClose(backend.DownloadBuffer(eager), replayed);
            }
        }
        finally
        {
            CudaDispatchPolicy.AllowTF32 = previousTf32;
            BlasProvider.SetThreadLocalDeterministicMode(previousDeterminism);
        }
    }

    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void ColdBlockingCapture_AndFreshBackend_UseSameGemmRoute(bool tf32)
    {
        // Use a distinct shape so that the first encounter is on a blocking stream, even
        // when the private nonblocking capture tests have already populated the device cache.
        const int rows = 176, columns = 144, inner = 160;
        bool previousTf32 = CudaDispatchPolicy.AllowTF32;
        bool? previousDeterminism = BlasProvider.GetThreadLocalDeterministicMode();
        try
        {
            BlasProvider.SetThreadLocalDeterministicMode(false);
            CudaDispatchPolicy.AllowTF32 = tf32;
            float[] hostA = Values(rows * inner, 1), hostB = Values(inner * columns, 2);
            float[] replayed;
            using (var first = RequireAmpereBackend())
            {
                using var a = first.AllocateBuffer(hostA);
                using var b = first.AllocateBuffer(hostB);
                using var c = first.AllocateBuffer(rows * columns);
                using var scope = new CudaGraphScope(first, first.DefaultStream.Handle);
                Skip.IfNot(scope.IsSupported, "CUDA graph capture is unavailable on this driver.");
                scope.BeginCapture();
                first.Gemm(a, b, c, rows, columns, inner);
                scope.EndCapture();
                scope.Replay();
                replayed = first.DownloadBuffer(c);
            }

            // Disposing the first handle must not discard the choice, including a classic fallback.
            using var second = RequireAmpereBackend();
            using var left = second.AllocateBuffer(hostA);
            using var right = second.AllocateBuffer(hostB);
            using var output = second.AllocateBuffer(rows * columns);
            second.Gemm(left, right, output, rows, columns, inner);
            // Matching empty or unwritten buffers would not establish that either GEMM ran.
            Assert.Equal(rows * columns, replayed.Length);
            Assert.DoesNotContain(replayed, value => !float.IsFinite(value));
            Assert.Contains(replayed, value => value != 0f);
            Assert.Equal(replayed, second.DownloadBuffer(output));
        }
        finally
        {
            CudaDispatchPolicy.AllowTF32 = previousTf32;
            BlasProvider.SetThreadLocalDeterministicMode(previousDeterminism);
        }
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double largest = 1e-30, worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            largest = Math.Max(largest, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs((double)actual[i] - expected[i]));
        }
        Assert.True(worst / largest <= 1e-4, $"replay differs from the eager GEMM by {worst / largest:G3}");
    }

    [SkippableFact]
    public void RunInGemmMathMode_PinsTheMode_WhateverTheLivePolicy()
    {
        using var backend = RequireAmpereBackend();
        WithPolicy(() =>
        {
            Assert.True(backend.GemmMathPolicyIsTf32);
            Assert.False(CudaBackend.RunInGemmMathMode(strict: true, () => backend.GemmMathPolicyIsTf32));

            CudaDispatchPolicy.AllowTF32 = false;
            Assert.False(backend.GemmMathPolicyIsTf32);
            // A comparison pinned to TF32 measures TF32 even after the policy turned strict, and nested pins restore.
            Assert.True(CudaBackend.RunInGemmMathMode(strict: false, () =>
                backend.GemmMathPolicyIsTf32
                && !CudaBackend.RunInGemmMathMode(strict: true, () => backend.GemmMathPolicyIsTf32)
                && backend.GemmMathPolicyIsTf32));
            Assert.False(backend.GemmMathPolicyIsTf32);
        });
    }

    [SkippableFact]
    public void CapturedGraph_IsRetired_OnlyWhenItRecordedTf32_AndThePolicyIsStrictNow()
    {
        using var backend = RequireAmpereBackend();
        WithPolicy(() =>
        {
            using var a = backend.AllocateBuffer(Values(M * K, 1));
            using var b = backend.AllocateBuffer(Values(K * N, 2));
            using var c = backend.AllocateBuffer(M * N);
            WarmUp(backend, a, b, c);

            IntPtr tf32Graph = backend.CaptureGraph(() => backend.Gemm(a, b, c, M, N, K));
            Skip.If(tf32Graph == IntPtr.Zero, "CUDA graph capture is unavailable: " + ((IGpuGraphCapture)backend).LastCaptureFailure);
            IntPtr strictGraph = IntPtr.Zero;
            try
            {
                Assert.False(backend.CapturedGraphRunsRetiredTf32(tf32Graph));
                CudaDispatchPolicy.AllowTF32 = false;
                Assert.True(backend.CapturedGraphRunsRetiredTf32(tf32Graph));

                strictGraph = backend.CaptureGraph(() => backend.Gemm(a, b, c, M, N, K));
                Assert.NotEqual(IntPtr.Zero, strictGraph);
                Assert.False(backend.CapturedGraphRunsRetiredTf32(strictGraph));

                // TF32 allowed again: the TF32 graph runs what the policy allows; a strict graph is never retired.
                CudaDispatchPolicy.AllowTF32 = true;
                Assert.False(backend.CapturedGraphRunsRetiredTf32(tf32Graph));
                Assert.False(backend.CapturedGraphRunsRetiredTf32(strictGraph));
            }
            finally
            {
                backend.DestroyCapturedGraph(tf32Graph);
                backend.DestroyCapturedGraph(strictGraph);
            }
            Assert.False(backend.CapturedGraphRunsRetiredTf32(tf32Graph));
        });
    }

    [SkippableFact]
    public void GraphedInferenceStep_RecapturesUnderTheStrictPolicy_AndTheRawScopeRefusesToReplay()
    {
        using var backend = RequireAmpereBackend();
        WithPolicy(() =>
        {
            using var a = backend.AllocateBuffer(Values(M * K, 1));
            using var b = backend.AllocateBuffer(Values(K * N, 2));
            using var c = backend.AllocateBuffer(M * N);
            WarmUp(backend, a, b, c);
            IntPtr stream = backend.DefaultStream.Handle;

            using (var scope = new CudaGraphScope(backend, stream))
            {
                Skip.IfNot(scope.IsSupported, "CUDA graph capture is unavailable on this driver.");
                scope.BeginCapture();
                backend.Gemm(a, b, c, M, N, K);
                scope.EndCapture();
                scope.Replay();
                CudaDispatchPolicy.AllowTF32 = false;
                Assert.True(scope.MathPolicyRetired);
                Assert.Throws<InvalidOperationException>(() => scope.Replay());
                CudaDispatchPolicy.AllowTF32 = true;
                Assert.False(scope.MathPolicyRetired);
            }

            using var step = new GraphedInferenceStep(backend, stream, () => backend.Gemm(a, b, c, M, N, K),
                new GraphedInferenceStepOptions { ThrowOnUnsupported = false });
            step.Prepare();
            step.Capture();
            Skip.IfNot(step.HasGraph, "CUDA graph capture is unavailable on this driver.");
            step.Replay();
            Assert.Equal(1, step.CaptureCount);

            // Strict FP32 now: the replay records the step again (cuBLAS in its strict mode) instead of running TF32.
            CudaDispatchPolicy.AllowTF32 = false;
            using var strictC = backend.AllocateBuffer(M * N);
            backend.Gemm(a, b, strictC, M, N, K);
            float[] expected = backend.DownloadBuffer(strictC);
            step.Replay();
            Assert.Equal(2, step.CaptureCount);
            float[] actual = backend.DownloadBuffer(c);
            double largest = 1e-30, worst = 0;
            for (int i = 0; i < expected.Length; i++)
            {
                largest = Math.Max(largest, Math.Abs(expected[i]));
                worst = Math.Max(worst, Math.Abs((double)actual[i] - expected[i]));
            }
            Assert.True(worst / largest <= 1e-4, $"replay after recapture differs from strict cuBLAS by {worst / largest:G3}");

            step.Replay();
            Assert.Equal(2, step.CaptureCount);   // captured under the live policy: replayed as is
        });
    }
}
#endif
