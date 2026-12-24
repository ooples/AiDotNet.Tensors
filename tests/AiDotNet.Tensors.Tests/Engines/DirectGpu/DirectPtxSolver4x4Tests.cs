#if NET5_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

// Runs real GPU work on the shared CUDA context: serialized with the other GPU tests so it
// cannot launch during another test's stream capture (CUDA error 901, capture invalidated).
[Collection("DirectGpuSerial")]
public class DirectPtxSolver4x4Tests
{
    [Fact]
    public void Emitters_ArePointerOnlyExactShapeAndWorkspaceFree()
    {
        string cholesky = PtxRegisterCholesky4x4F32Kernel.EmitPtx(8, 6, 1024);
        Assert.Contains(PtxRegisterCholesky4x4F32Kernel.EntryPoint, cholesky);
        Assert.Equal(3, Count(cholesky, ".param .u64"));
        Assert.DoesNotContain(".param .u32", cholesky, StringComparison.Ordinal);
        Assert.DoesNotContain(".local", cholesky, StringComparison.Ordinal);
        Assert.DoesNotContain(".shared", cholesky, StringComparison.Ordinal);
        Assert.DoesNotContain("%n", cholesky, StringComparison.Ordinal);
        Assert.DoesNotContain("stride", cholesky, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("@%p0 bra.uni", cholesky, StringComparison.Ordinal);
        Assert.DoesNotContain(", -%f", cholesky, StringComparison.Ordinal);
        Assert.Contains(".reg .f32 %solver_neg;", cholesky, StringComparison.Ordinal);
        Assert.Contains("rsqrt.approx.f32 %solver_recip", cholesky, StringComparison.Ordinal);
        Assert.Contains(
            "fma.rn.f32 %solver_recip_correction, %solver_neg, %solver_recip_correction, 0f3FC00000;",
            cholesky,
            StringComparison.Ordinal);

        foreach (DirectPtxSolver4x4Operation operation in Enum.GetValues<DirectPtxSolver4x4Operation>())
        {
            string ptx = PtxRegisterSolver4x4F32Kernel.EmitPtx(8, 6, operation, 1024);
            int expectedPointers = operation switch
            {
                DirectPtxSolver4x4Operation.SolveBackwardVector => 5,
                DirectPtxSolver4x4Operation.SvdReduced or
                DirectPtxSolver4x4Operation.LuSolveVector or
                DirectPtxSolver4x4Operation.LdlSolveVectorLower or
                DirectPtxSolver4x4Operation.GeneralSolveVector => 4,
                _ => 3
            };
            Assert.Equal(expectedPointers, Count(ptx, ".param .u64"));
            Assert.DoesNotContain(".param .u32", ptx, StringComparison.Ordinal);
            Assert.DoesNotContain(".local", ptx, StringComparison.Ordinal);
            Assert.DoesNotContain(".shared", ptx, StringComparison.Ordinal);
            Assert.DoesNotContain("stride", ptx, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("@%p0 bra.uni", ptx, StringComparison.Ordinal);
            Assert.DoesNotContain("@!%p0 bra.uni", ptx, StringComparison.Ordinal);
            Assert.Contains("mul.wide.u32", ptx, StringComparison.Ordinal);
            Assert.Contains("st.global", ptx, StringComparison.Ordinal);
            Assert.DoesNotContain(", -%f", ptx, StringComparison.Ordinal);
            Assert.Contains(".reg .f32 %solver_neg;", ptx, StringComparison.Ordinal);
            Assert.Contains(".reg .f32 %solver_recip;", ptx, StringComparison.Ordinal);
            for (int parameter = 0; parameter < expectedPointers; parameter++)
                Assert.DoesNotContain($"mul.wide.u32 %rd{parameter},", ptx, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void ShapesAndArchitectures_AreExactAndUnpromoted()
    {
        Assert.True(DirectPtxArchitecture.IsCholesky4x4ExperimentArchitecture(8, 6));
        Assert.True(DirectPtxArchitecture.IsSolver4x4ExperimentArchitecture(8, 6));
        Assert.False(DirectPtxArchitecture.IsSolver4x4ExperimentArchitecture(8, 0));
        Assert.False(DirectPtxArchitecture.IsSolver4x4ExperimentArchitecture(8, 9));
        Assert.False(DirectPtxArchitecture.IsSolver4x4ExperimentArchitecture(9, 0));
        foreach (int batch in new[] { 1024, 4096, 16384, 65536 })
        {
            Assert.True(PtxRegisterCholesky4x4F32Kernel.IsSupportedBatchCount(batch));
            Assert.False(PtxRegisterCholesky4x4F32Kernel.IsPromotedShape(batch));
            Assert.True(PtxRegisterSolver4x4F32Kernel.IsSupportedBatchCount(batch));
            foreach (DirectPtxSolver4x4Operation operation in Enum.GetValues<DirectPtxSolver4x4Operation>())
                Assert.False(PtxRegisterSolver4x4F32Kernel.IsPromotedShape(operation, batch));
        }
        Assert.False(PtxRegisterSolver4x4F32Kernel.IsSupportedBatchCount(1));
        Assert.Equal(new[] { 16, 32, 64, 128, 256 }, DirectPtxSolver4x4Autotuner.Candidates.ToArray());
        Assert.Equal(30, DirectPtxSolver4x4Autotuner.TuneWarmups);
        Assert.Equal(101, DirectPtxSolver4x4Autotuner.TuneSamples);
        Assert.Equal(10, DirectPtxSolver4x4Autotuner.TuneLaunchesPerSample);
        Assert.Equal(1000, DirectPtxSolver4x4Autotuner.LaunchesPerSample(1024));
        Assert.Equal(10, DirectPtxSolver4x4Autotuner.LaunchesPerSample(4096));
        Assert.Equal(.01f, DirectPtxSolver4x4Autotuner.MinimumRelativeImprovement);
        DirectPtxSolver4x4Autotuner.ValidateBlockThreads(16);
        Assert.Contains(
            "mad.lo.u32 %r2, %r1, 16, %r0;",
            PtxRegisterCholesky4x4F32Kernel.EmitPtx(8, 6, 1024, 16),
            StringComparison.Ordinal);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            DirectPtxSolver4x4Autotuner.ValidateBlockThreads(8));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            PtxRegisterSolver4x4F32Kernel.EmitPtx(8, 6, DirectPtxSolver4x4Operation.LuFactor, 1));
    }

    [Theory]
    [InlineData(null, 1, "spin")]
    [InlineData("", 1, "spin")]
    [InlineData(" SPIN ", 1, "spin")]
    [InlineData("auto", 0, "auto")]
    [InlineData("yield", 2, "yield")]
    [InlineData("blocking", 4, "blocking")]
    public void CudaContextScheduling_IsExplicitAndDefaultsToLowLatency(
        string? value, int expectedFlags, string expectedDescription)
    {
        uint flags = CudaContextScheduling.Resolve(value);

        Assert.Equal((uint)expectedFlags, flags);
        Assert.Equal(expectedDescription, CudaContextScheduling.Describe(flags));
    }

    [Fact]
    public void CudaContextScheduling_RejectsUnknownPolicy()
    {
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(
            () => CudaContextScheduling.Resolve("park-sometimes"));

        Assert.Contains(CudaContextScheduling.EnvironmentVariable, error.Message, StringComparison.Ordinal);
        Assert.Equal("unknown(99)", CudaContextScheduling.Describe(99));
    }

    [Fact]
    public void Autotuner_Requires_Reproducible_Improvement_To_Replace_Smaller_Geometry()
    {
        int selected = DirectPtxSolver4x4Autotuner.Select(candidate => candidate switch
        {
            32 => Enumerable.Repeat(1.000f, 101).ToArray(),
            64 => Enumerable.Repeat(0.995f, 101).ToArray(),
            128 => Enumerable.Repeat(0.989f, 101).ToArray(),
            _ => Enumerable.Repeat(1.100f, 101).ToArray()
        });

        Assert.Equal(128, selected);
    }

    [Fact]
    public void SolverGateOverride_IsThreadLocal()
    {
        bool? previous = DirectPtxFeatureGate.Solver4x4ExperimentOverride;
        try
        {
            DirectPtxFeatureGate.Solver4x4ExperimentOverride = true;
            Assert.True(DirectPtxFeatureGate.IsLuFactor4x4Enabled);
            bool? observed = null;
            var thread = new Thread(() => observed = DirectPtxFeatureGate.Solver4x4ExperimentOverride);
            thread.Start();
            thread.Join();
            Assert.Null(observed);
            DirectPtxFeatureGate.Solver4x4ExperimentOverride = false;
            Assert.False(DirectPtxFeatureGate.IsSvd4x4Enabled);
        }
        finally
        {
            DirectPtxFeatureGate.Solver4x4ExperimentOverride = previous;
        }
    }

    [Fact]
    public void CoverageManifest_AssignsEverySolverFamilyCellExactlyOnce()
    {
        string[] critical =
        [
            "Linalg.CholeskyEx", "Linalg.LuFactor", "Linalg.LuSolve",
            "Linalg.LdlFactor", "Linalg.LdlSolve", "Linalg.QR(reduced)",
            "Linalg.QR(complete/r)", "Linalg.Eigh(upper)", "Linalg.Eigh(lower)",
            "Linalg.Svd", "Linalg.SvdLowRank", "Linalg.SvdLowRankRandomized", "Linalg.Solve", "Linalg.SolveEx",
            "Linalg.SolveTriangular", "Linalg.Lstsq", "Linalg.Cholesky backward",
            "Linalg.Solve backward",
            "IExtendedLinalgBackend.LinalgLuSolve", "IExtendedLinalgBackend.LinalgSvdReduced"
        ];
        string[] actual = DirectPtxSolverCoverageManifest.All.Select(cell => cell.Api).ToArray();
        Assert.Equal(actual.Length, actual.Distinct(StringComparer.Ordinal).Count());
        Assert.All(critical, api => Assert.Contains(
            DirectPtxSolverCoverageManifest.Get(api).Status,
            new[]
            {
                DirectPtxSolverCoverageStatus.ExperimentalDirectPtx,
                DirectPtxSolverCoverageStatus.CoveredByExperimentalPrimitive
            }));
        Assert.All(DirectPtxSolverCoverageManifest.All, cell =>
        {
            Assert.False(string.IsNullOrWhiteSpace(cell.ExistingImplementation));
            Assert.False(string.IsNullOrWhiteSpace(cell.DirectPtxAssignment));
        });
        Assert.Throws<KeyNotFoundException>(() => DirectPtxSolverCoverageManifest.Get("unassigned"));
    }

    [SkippableTheory]
    [InlineData("cholesky")]
    [InlineData("lu-factor")]
    [InlineData("qr")]
    [InlineData("eigh")]
    [InlineData("eigh-lower")]
    [InlineData("svd")]
    [InlineData("lu-solve")]
    [InlineData("ldl-factor")]
    [InlineData("ldl-solve")]
    [InlineData("solve")]
    [InlineData("tri-lower")]
    [InlineData("tri-upper")]
    [InlineData("chol-backward")]
    [InlineData("solve-backward")]
    public void DriverOnlySolverFamily_MatchesStructuralOracleAndResourceGate(string operationName)
    {
        Skip.IfNot(DirectPtxRuntime.IsAvailable, "Requires an NVIDIA CUDA driver and GPU.");
        using var runtime = new DirectPtxRuntime();
        Skip.IfNot(DirectPtxArchitecture.IsSolver4x4ExperimentArchitecture(
            runtime.ComputeCapabilityMajor, runtime.ComputeCapabilityMinor),
            "The checked-in solver family is admitted only on SM86.");

        const int batch = 1024;
        float[] matrix = RepeatMatrix(batch,
        [
            9f, 1f, 2f, 0.5f,
            1f, 8f, 0.25f, 1f,
            2f, 0.25f, 7f, 0.75f,
            0.5f, 1f, 0.75f, 6f
        ]);
        if (operationName == "qr")
        {
            // The identity, a matrix that starts with a zero, one with a zero column, and one whose squares underflow.
            float[] special =
            [
                1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f,
                0f, 1f, 2f, 1f, 2f, 3f, -1f, 2f, 0f, 2f, 5f, 1f, 1f, 0f, 1f, 3f,
                0f, 1f, 2f, 1f, 0f, 3f, -1f, 2f, 0f, 2f, 5f, 1f, 0f, 0f, 1f, 3f,
                3e-25f, 1e-25f, 2e-25f, 1e-25f, 2e-25f, -4e-25f, 1e-25f, 2e-25f,
                1e-25f, 2e-25f, 5e-25f, 1e-25f, -1e-25f, 0f, 1e-25f, 3e-25f
            ];
            special.CopyTo(matrix, 0);
        }

        using var input = runtime.AllocateBytes((nuint)(matrix.Length * sizeof(float)));
        input.Upload<float>(matrix);

        if (operationName == "cholesky")
        {
            using var kernel = new PtxRegisterCholesky4x4F32Kernel(runtime, batch);
            using var output = runtime.AllocateBytes((nuint)(matrix.Length * sizeof(float)));
            using var info = runtime.AllocateBytes((nuint)(batch * sizeof(int)));
            DirectPtxTensorView inputView = DirectPtxTensorView.CreateOwned(
                input, kernel.Blueprint.Tensors[0]);
            DirectPtxTensorView outputView = DirectPtxTensorView.CreateOwned(
                output, kernel.Blueprint.Tensors[1]);
            DirectPtxTensorView infoView = DirectPtxTensorView.CreateOwned(
                info, kernel.Blueprint.Tensors[2]);
            kernel.Launch(inputView, outputView, infoView);
            runtime.Synchronize();
            float[] factor = new float[matrix.Length]; output.Download<float>(factor);
            int[] status = new int[batch]; info.Download<int>(status);
            Assert.All(status, value => Assert.Equal(0, value));
            Assert.True(MaxCholeskyResidual(matrix, factor, 8) <= 2e-4f);
            for (int i = 0; i < 8; i++) kernel.Launch(inputView, outputView, infoView);
            runtime.Synchronize();
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 101; i++) kernel.Launch(inputView, outputView, infoView);
            long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            runtime.Synchronize();
            Assert.Equal(0, allocated);
            AssertResource(kernel.Audit);
            return;
        }

        DirectPtxSolver4x4Operation operation = operationName switch
        {
            "lu-factor" => DirectPtxSolver4x4Operation.LuFactor,
            "qr" => DirectPtxSolver4x4Operation.QrReduced,
            "eigh" => DirectPtxSolver4x4Operation.EighUpper,
            "eigh-lower" => DirectPtxSolver4x4Operation.EighLower,
            "svd" => DirectPtxSolver4x4Operation.SvdReduced,
            "lu-solve" => DirectPtxSolver4x4Operation.LuSolveVector,
            "ldl-factor" => DirectPtxSolver4x4Operation.LdlFactorLower,
            "ldl-solve" => DirectPtxSolver4x4Operation.LdlSolveVectorLower,
            "solve" => DirectPtxSolver4x4Operation.GeneralSolveVector,
            "tri-lower" => DirectPtxSolver4x4Operation.TriangularSolveVectorLower,
            "tri-upper" => DirectPtxSolver4x4Operation.TriangularSolveVectorUpper,
            "chol-backward" => DirectPtxSolver4x4Operation.CholeskyBackwardLower,
            _ => DirectPtxSolver4x4Operation.SolveBackwardVector
        };
        using var solver = new PtxRegisterSolver4x4F32Kernel(runtime, operation, batch);
        using var second = runtime.AllocateBytes(solver.Blueprint.Tensors[1].RequiredBytes);
        using var third = runtime.AllocateBytes(solver.Blueprint.Tensors[2].RequiredBytes);
        second.Upload<float>(new float[checked((int)(solver.Blueprint.Tensors[1].RequiredBytes / sizeof(float)))]);
        third.Upload<float>(new float[checked((int)(solver.Blueprint.Tensors[2].RequiredBytes / sizeof(float)))]);
        if (solver.Blueprint.Tensors.Count == 3)
        {
            solver.Launch3(
                DirectPtxTensorView.CreateOwned(input, solver.Blueprint.Tensors[0]),
                DirectPtxTensorView.CreateOwned(second, solver.Blueprint.Tensors[1]),
                DirectPtxTensorView.CreateOwned(third, solver.Blueprint.Tensors[2]));
            runtime.Synchronize();
        }
        else if (operation == DirectPtxSolver4x4Operation.LuSolveVector)
        {
            float[] identity = RepeatMatrix(batch,
                [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
            int[] pivots = Enumerable.Range(0, batch).SelectMany(_ => new[] { 0, 1, 2, 3 }).ToArray();
            float[] rhs = Enumerable.Range(0, batch).SelectMany(_ => new[] { 1f, 2f, 3f, 4f }).ToArray();
            input.Upload<float>(identity); second.Upload<int>(pivots); third.Upload<float>(rhs);
            using var fourth = runtime.AllocateBytes(solver.Blueprint.Tensors[3].RequiredBytes);
            solver.Launch4(
                DirectPtxTensorView.CreateOwned(input, solver.Blueprint.Tensors[0]),
                DirectPtxTensorView.CreateOwned(second, solver.Blueprint.Tensors[1]),
                DirectPtxTensorView.CreateOwned(third, solver.Blueprint.Tensors[2]),
                DirectPtxTensorView.CreateOwned(fourth, solver.Blueprint.Tensors[3]));
            runtime.Synchronize();
            float[] actual = new float[rhs.Length]; fourth.Download<float>(actual);
            Assert.Equal(rhs, actual);
        }
        else if (solver.Blueprint.Tensors.Count == 4)
        {
            using var fourth = runtime.AllocateBytes(solver.Blueprint.Tensors[3].RequiredBytes);
            solver.Launch4(
                DirectPtxTensorView.CreateOwned(input, solver.Blueprint.Tensors[0]),
                DirectPtxTensorView.CreateOwned(second, solver.Blueprint.Tensors[1]),
                DirectPtxTensorView.CreateOwned(third, solver.Blueprint.Tensors[2]),
                DirectPtxTensorView.CreateOwned(fourth, solver.Blueprint.Tensors[3]));
            runtime.Synchronize();
        }
        else
        {
            using var fourth = runtime.AllocateBytes(solver.Blueprint.Tensors[3].RequiredBytes);
            using var fifth = runtime.AllocateBytes(solver.Blueprint.Tensors[4].RequiredBytes);
            solver.Launch5(
                DirectPtxTensorView.CreateOwned(input, solver.Blueprint.Tensors[0]),
                DirectPtxTensorView.CreateOwned(second, solver.Blueprint.Tensors[1]),
                DirectPtxTensorView.CreateOwned(third, solver.Blueprint.Tensors[2]),
                DirectPtxTensorView.CreateOwned(fourth, solver.Blueprint.Tensors[3]),
                DirectPtxTensorView.CreateOwned(fifth, solver.Blueprint.Tensors[4]));
            runtime.Synchronize();
        }
        if (operation == DirectPtxSolver4x4Operation.QrReduced)
        {
            var (q, r) = AiDotNet.Tensors.LinearAlgebra.Decompositions.QrDecomposition.Compute(
                new Tensor<float>(matrix, new[] { batch, 4, 4 }), "reduced");
            float[] actualQ = new float[matrix.Length], actualR = new float[matrix.Length];
            second.Download<float>(actualQ);
            third.Download<float>(actualR);
            for (int i = 0; i < matrix.Length; i++)
            {
                Assert.True(Math.Abs(q.GetDataArray()[i] - actualQ[i]) <= 1e-5f, $"Q[{i}]");
                // Relative to the matrix, so that a small one is compared as well.
                float largest = r.GetDataArray().Skip(i / 16 * 16).Take(16).Max(v => Math.Abs(v));
                Assert.True(Math.Abs(r.GetDataArray()[i] - actualR[i]) <= Math.Min(1e-4f, 2e-5f * largest), $"R[{i}]");
            }
        }
        AssertResource(solver.Audit);
    }

    [SkippableFact]
    public void CudaBackend_StableBindingCapturesReplaysAndRetiresWithoutHotAllocations()
    {
        Skip.IfNot(DirectPtxRuntime.IsAvailable, "Requires an NVIDIA CUDA driver and GPU.");
        bool? previous = DirectPtxFeatureGate.Cholesky4x4ExperimentOverride;
        DirectPtxFeatureGate.Cholesky4x4ExperimentOverride = true;
        try
        {
            using var backend = new CudaBackend();
            Skip.IfNot(backend.IsDirectPtxCholesky4x4Enabled,
                "Requires the validated SM86 solver architecture.");

            const int batch = 1024;
            float[] matrix = RepeatMatrix(batch,
            [
                9f, 1f, 2f, 0.5f,
                1f, 8f, 0.25f, 1f,
                2f, 0.25f, 7f, 0.75f,
                0.5f, 1f, 0.75f, 6f
            ]);
            using var input = backend.AllocateBuffer(matrix);
            using var output = backend.AllocateBuffer(matrix.Length);
            using var info = backend.AllocateByteBuffer(batch * sizeof(int));
            Assert.True(backend.PrewarmDirectPtxCholesky4x4(batch), backend.DirectPtxLastError);

            backend.LinalgCholesky(input, output, info, batch, 4, upper: false);
            Assert.Equal(0, backend.DirectPtxCholesky4x4BoundGraphCount);
            backend.LinalgCholesky(input, output, info, batch, 4, upper: false);
            Assert.Equal(1, backend.DirectPtxCholesky4x4BoundGraphCount);
            backend.Synchronize();

            for (int i = 0; i < 64; i++)
                backend.LinalgCholesky(input, output, info, batch, 4, upper: false);
            backend.Synchronize();
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 101; i++)
                backend.LinalgCholesky(input, output, info, batch, 4, upper: false);
            long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            backend.Synchronize();
            Assert.Equal(0, allocated);
            Assert.True(MaxCholeskyResidual(matrix, backend.DownloadBuffer(output), 8) <= 2e-4f);

            using var replacementOutput = backend.AllocateBuffer(matrix.Length);
            using var replacementInfo = backend.AllocateByteBuffer(batch * sizeof(int));
            backend.LinalgCholesky(
                input, replacementOutput, replacementInfo, batch, 4, upper: false);
            Assert.Equal(0, backend.DirectPtxCholesky4x4BoundGraphCount);
            backend.LinalgCholesky(
                input, replacementOutput, replacementInfo, batch, 4, upper: false);
            Assert.Equal(1, backend.DirectPtxCholesky4x4BoundGraphCount);
            backend.Synchronize();
            Assert.True(MaxCholeskyResidual(
                matrix, backend.DownloadBuffer(replacementOutput), 8) <= 2e-4f);

            IntPtr explicitGraph = backend.CaptureGraph(() => backend.LinalgCholesky(
                input, replacementOutput, replacementInfo, batch, 4, upper: false));
            Assert.NotEqual(IntPtr.Zero, explicitGraph);
            try
            {
                backend.EnqueueCapturedGraph(explicitGraph);
                backend.Synchronize();
            }
            finally
            {
                backend.DestroyCapturedGraph(explicitGraph);
            }
            Assert.Equal(1, backend.DirectPtxCholesky4x4BoundGraphCount);
        }
        finally
        {
            DirectPtxFeatureGate.Cholesky4x4ExperimentOverride = previous;
        }
    }

    private static void AssertResource(DirectPtxKernelAudit audit)
    {
        Assert.Equal(0, audit.Function.LocalBytesPerThread);
        Assert.Equal(0, audit.Function.StaticSharedBytes);
        Assert.True(audit.ActiveBlocksPerMultiprocessor >= 2);
    }

    private static int Count(string text, string value) =>
        (text.Length - text.Replace(value, string.Empty, StringComparison.Ordinal).Length) / value.Length;

    private static float[] RepeatMatrix(int count, float[] source)
    {
        var result = new float[count * 16];
        for (int i = 0; i < count; i++) Array.Copy(source, 0, result, i * 16, 16);
        return result;
    }

    private static float MaxCholeskyResidual(float[] a, float[] l, int matrices)
    {
        float maximum = 0;
        for (int batch = 0; batch < matrices; batch++)
        for (int row = 0; row < 4; row++)
        for (int col = 0; col < 4; col++)
        {
            float sum = 0;
            for (int k = 0; k < 4; k++) sum += l[batch * 16 + row * 4 + k] * l[batch * 16 + col * 4 + k];
            maximum = Math.Max(maximum, Math.Abs(sum - a[batch * 16 + row * 4 + col]));
        }
        return maximum;
    }
}
#endif
