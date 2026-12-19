using System.Linq;
using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Running;
using AiDotNet.Tensors.Benchmarks;

namespace AiDotNet.Tensors.Benchmarks;

class Program
{
    // TensorFlow.Binding NuGet is not built in Release mode, so we must disable the validator
    private static readonly IConfig BenchConfig = DefaultConfig.Instance
        .WithOptions(ConfigOptions.DisableOptimizationsValidator)
        .WithBuildTimeout(TimeSpan.FromMinutes(5));

    static void Main(string[] args)
    {
        // Reduced-precision (BF16/FP16) CPU GEMM against FP32, and the detected ISA.
        if (args.Length > 0 && args[0] == "--verify-lowp")
        {
            Environment.ExitCode = ReducedPrecisionVerify.Run(args);
            return;
        }
        if (args.Length > 2 && args[0] == "--lowp-dump")
        {
            Environment.ExitCode = ReducedPrecisionGemmBench.Dump(args);
            return;
        }
        if (args.Length > 0 && args[0] == "--lowp-gemm")
        {
            Environment.ExitCode = ReducedPrecisionGemmBench.Run(args);
            return;
        }

        // GPU-free cubin generation and verification for the spectral family.
        if (args.Length > 0 && args[0] == "--resident-program")
        {
            Environment.ExitCode = ResidentProgramBench.Run(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--parity-step")
        {
            Environment.ExitCode = ParityStepProbe.Run(args);
            return;
        }

        // GPU-free cubin generation, verification and SASS audit for the capsule-squash family (#833).
        if (args.Length > 0 && args[0] == "--generate-direct-ptx-capsule-cubins")
        {
            Environment.ExitCode = DirectPtxCapsuleCubinTool.Generate(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--verify-direct-ptx-capsule-cubins")
        {
            Environment.ExitCode = DirectPtxCapsuleCubinTool.Verify(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--audit-direct-ptx-capsule-sass")
        {
            Environment.ExitCode = DirectPtxCapsuleCubinTool.AuditSass(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--generate-direct-ptx-spectral-cubins")
        {
            Environment.ExitCode = DirectPtxSpectralCubinTool.Generate(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--verify-direct-ptx-spectral-cubins")
        {
            Environment.ExitCode = DirectPtxSpectralCubinTool.Verify(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--audit-direct-ptx-spectral-sass")
        {
            Environment.ExitCode = DirectPtxSpectralCubinTool.AuditSass(args);
            return;
        }

        // GPU-free cubin generation and verification for the online-attention family.
        // The tool contract accepts only operands, so strip the dispatch flag exactly once.
        if (args.Length > 0 && args[0] == "--generate-direct-ptx-attention-offline-cubins")
        {
            Environment.ExitCode = DirectPtxAttentionOfflineCubinTool.Generate(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--verify-direct-ptx-attention-offline-cubins")
        {
            Environment.ExitCode = DirectPtxAttentionOfflineCubinTool.Verify(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--audit-direct-ptx-attention-offline-sass")
        {
            Environment.ExitCode = DirectPtxAttentionOfflineCubinTool.AuditSass(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--direct-ptx-attention")
        {
            DirectPtxAttentionExperiment.Run();
            return;
        }

        if (args.Length > 0 && args[0] == "--direct-ptx-fused-attention")
        {
            DirectPtxFusedAttentionExperiment.Run();
            return;
        }

        if (args.Length > 0 && args[0] == "--direct-ptx-online-attention")
        {
            DirectPtxOnlineAttentionExperiment.Run();
            return;
        }

        if (args.Length > 0 && args[0] == "--direct-ptx-gpu-matrix")
        {
            DirectPtxGpuMatrixExperiment.Run();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-attention-family")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxAttentionFamilyExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-decode")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxDecodeExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-paged-prefill")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxPagedPrefillExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-attention-backward")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxAttentionBackwardExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-flash-attention-backward")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxFlashAttentionBackwardExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-qkv-rope-cache")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            bool includeExternal = !args.Contains("--no-external", StringComparer.Ordinal);
            DirectPtxQkvRopeCacheExperiment.Run(runs, includeExternal);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-vision-box-iou")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxVisionBoxIouExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-vision-family")
        {
            // Documented usage: --direct-ptx-vision-family [runs] [operation].
            // Parse the optional run count first, then the optional operation, and
            // reject any trailing token the handler cannot consume instead of
            // silently discarding it.
            int runs = 3;
            int index = 1;
            if (index < args.Length && int.TryParse(args[index], out int parsedRuns))
            {
                runs = parsedRuns;
                index++;
            }
            string? operation = null;
            if (index < args.Length)
            {
                operation = args[index];
                index++;
            }
            if (index < args.Length)
            {
                Console.Error.WriteLine(
                    "Usage: --direct-ptx-vision-family [runs] [operation]");
                Environment.ExitCode = 1;
                return;
            }
            DirectPtxVisionFamilyExperiment.Run(runs, operation);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-rng-dropout")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            bool includeExternal = !args.Contains("--no-external", StringComparer.Ordinal);
            DirectPtxRngDropoutExperiment.Run(runs, includeExternal);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-rng-stochastic")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            bool includeExternal = !args.Contains("--no-external", StringComparer.Ordinal);
            int familyIndex = Array.IndexOf(args, "--family");
            string? family = familyIndex >= 0 && familyIndex + 1 < args.Length
                ? args[familyIndex + 1]
                : null;
            int operationIndex = Array.IndexOf(args, "--operation");
            string? operation = operationIndex >= 0 && operationIndex + 1 < args.Length
                ? args[operationIndex + 1]
                : null;
            DirectPtxRngStochasticExperiment.Run(runs, includeExternal, family, operation);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-complex-multiply")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            bool oracleOnly = args.Contains("--oracle-only", StringComparer.Ordinal);
            DirectPtxComplexMultiplyExperiment.Run(runs, oracleOnly);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-residual-rmsnorm")
        {
            DirectPtxResidualRmsNormExperiment.Run();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-residual-layernorm-gelu")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxResidualLayerNormGeluExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-normalization")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            string scope = args.Length > 2 ? args[2] : "all";
            DirectPtxNormalizationExperiment.Run(runs, scope);
            return;
        }
        if (args.Length > 0 && args[0] == "--export-direct-ptx-normalization-cubins")
        {
            string outputDirectory = args.Length > 1
                ? args[1]
                : Path.Combine("src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA", "Ptx", "Artifacts", "sm86");
            DirectPtxNormalizationArtifactTool.Run(outputDirectory);
            return;
        }
        if (args.Length > 0 && args[0] == "--verify-direct-ptx-normalization-cubins")
        {
            string artifactDirectory = args.Length > 1
                ? args[1]
                : Path.Combine("src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA", "Ptx", "Artifacts", "sm86");
            DirectPtxNormalizationArtifactTool.Verify(artifactDirectory);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-fused-linear")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxFusedLinearExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--ptx-campaign")
        {
            DirectPtxDenseLinearFullExperiment.RunPtxCampaign(args);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-dense-linear-full")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            bool includePython = !args.Contains("--no-python", StringComparer.Ordinal);
            bool tuneFp16TensorCore = args.Contains(
                "--autotune-fp16-m16", StringComparer.Ordinal);
            string? onlyOperation = args.FirstOrDefault(
                argument => argument.StartsWith("--only=", StringComparison.Ordinal))?[7..];
            DirectPtxDenseLinearFullExperiment.Run(
                runs, includePython, onlyOperation, tuneFp16TensorCore);
            return;
        }
        if (args.Length > 0 && args[0] == "--export-direct-ptx-dense-linear-cubins")
        {
            string outputDirectory = args.Length > 1
                ? args[1]
                : Path.Combine("src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA", "Ptx", "Artifacts", "sm86", "dense-linear");
            DirectPtxDenseLinearArtifactTool.Export(outputDirectory);
            return;
        }
        if (args.Length > 0 && args[0] == "--verify-direct-ptx-dense-linear-cubins")
        {
            string artifactDirectory = args.Length > 1
                ? args[1]
                : Path.Combine("src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA", "Ptx", "Artifacts", "sm86", "dense-linear");
            DirectPtxDenseLinearArtifactTool.Verify(artifactDirectory);
            return;
        }
        if (args.Length > 0 && args[0] == "--audit-direct-ptx-dense-linear-sass")
        {
            if (args.Length < 2)
                throw new ArgumentException("Pass the absolute nvdisasm executable path.");
            string artifactDirectory = args.Length > 2
                ? args[2]
                : Path.Combine("src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA", "Ptx", "Artifacts", "sm86", "dense-linear");
            string evidenceDirectory = args.Length > 3
                ? args[3]
                : Path.Combine("artifacts", "direct-ptx", "dense-linear", "sass");
            DirectPtxDenseLinearSassAuditTool.Run(
                args[1], artifactDirectory, evidenceDirectory);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-mixed-linear")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxMixedLinearExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-mixed-linear-m16")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxMixedLinearExperiment.RunM16(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-w8a8-linear")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxW8A8LinearExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-geglu")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxGeGluExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-geglu-backward")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxGeGluExperiment.RunBackward(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-swiglu")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxGeGluExperiment.RunSwiGluForward(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-softmax")
        {
            // main reshaped Run to take an OPERATION FILTER rather than a run count, so forward
            // the trailing arguments instead of parsing one as an iteration count.
            DirectPtxSoftmaxExperiment.Run(args.Length > 1 ? args[1..] : System.Array.Empty<string>());
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-reduction")
        {
            DirectPtxReductionExperiment.Run(
                args.Length > 1 && int.TryParse(args[1], out int reductionRuns) ? reductionRuns : 1);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-l2normalize")
        {
            DirectPtxL2NormalizeExperiment.Run(
                args.Length > 1 && int.TryParse(args[1], out int l2Runs) ? l2Runs : 1);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-gather")
        {
            DirectPtxGatherExperiment.Run(
                args.Length > 1 && int.TryParse(args[1], out int gatherRuns) ? gatherRuns : 1);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-mse-loss")
        {
            DirectPtxMseLossExperiment.Run(
                args.Length > 1 && int.TryParse(args[1], out int mseRuns) ? mseRuns : 1);
            return;
        }

        // GPU-free cubin generation, verification and SASS audit for the loss family.
        if (args.Length > 0 && args[0] == "--generate-direct-ptx-loss-cubins")
        {
            Environment.ExitCode = DirectPtxLossCubinTool.Generate(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--verify-direct-ptx-loss-cubins")
        {
            Environment.ExitCode = DirectPtxLossCubinTool.Verify(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--audit-direct-ptx-loss-sass")
        {
            Environment.ExitCode = DirectPtxLossCubinTool.AuditSass(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--direct-ptx-cast-fp16")
        {
            DirectPtxCastFp16Experiment.Run(
                args.Length > 1 && int.TryParse(args[1], out int castRuns) ? castRuns : 1);
            return;
        }

        // GPU-free cubin generation, verification and SASS audit for the optimizer family.
        // Without these the artifact pipeline had no way to invoke DirectPtxOptimizerCubinTool
        // through the benchmark executable, which is how every other family is driven.
        if (args.Length > 0 && args[0] == "--generate-direct-ptx-optimizer-cubins")
        {
            Environment.ExitCode = DirectPtxOptimizerCubinTool.Generate(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--verify-direct-ptx-optimizer-cubins")
        {
            Environment.ExitCode = DirectPtxOptimizerCubinTool.Verify(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--audit-direct-ptx-optimizer-sass")
        {
            Environment.ExitCode = DirectPtxOptimizerCubinTool.AuditSass(args);
            return;
        }

        if (args.Length > 0 && args[0] == "--direct-ptx-sgd-momentum")
        {
            DirectPtxSgdMomentumExperiment.Run(
                args.Length > 1 && int.TryParse(args[1], out int sgdRuns) ? sgdRuns : 1);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-global-avgpool")
        {
            DirectPtxGlobalAvgPoolExperiment.Run(
                args.Length > 1 && int.TryParse(args[1], out int gapRuns) ? gapRuns : 1);
            return;
        }
        if (args.Length > 0 && args[0] == "--audit-direct-ptx-normalization-sass")
        {
            if (args.Length < 2)
                throw new ArgumentException("Pass the absolute nvdisasm executable path.");
            string artifactDirectory = args.Length > 2
                ? args[2]
                : Path.Combine("src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA", "Ptx", "Artifacts", "sm86");
            string evidenceDirectory = args.Length > 3
                ? args[3]
                : Path.Combine("artifacts", "direct-ptx", "normalization", "sass");
            DirectPtxSassAuditTool.Run(args[1], artifactDirectory, evidenceDirectory);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-fused-linear")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxFusedLinearExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-mixed-linear")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxMixedLinearExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-mixed-linear-m16")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxMixedLinearExperiment.RunM16(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-w8a8-linear")
        {
            int runs = args.Length > 1 && int.TryParse(args[1], out int parsed) ? parsed : 3;
            DirectPtxW8A8LinearExperiment.Run(runs);
            return;
        }
        if (args.Length > 0 && args[0] == "--resident-spike")
        {
            ResidentProgramSpike.Run();
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-vector-ab")
        {
            KernelConveyorTool.Run("vector-ab", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-coarsen-ab")
        {
            KernelConveyorTool.Run("coarsen-ab", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-autotune")
        {
            KernelAutotuneTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-splitk")
        {
            KernelSplitTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--head-to-head")
        {
            HeadToHeadTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-oracle")
        {
            KernelOracleTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-oracle-incumbents")
        {
            HandWrittenKernelOracleTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-competitor")
        {
            KernelCompetitorTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-championship")
        {
            KernelChampionshipTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-championship")
        {
            KernelChampionshipTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-identity")
        {
            KernelIdentityTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-arch-validate")
        {
            KernelArchitectureTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--warp-tile-sweep")
        {
            WarpTileSweepTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--multiout-check")
        {
            MultiOutputCheckTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--algebra-check")
        {
            AlgebraCheckTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--gather-check")
        {
            GatherScatterCheckTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--tensorcore-check")
        {
            TensorCoreCheckTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--frontend-check")
        {
            FrontEndCheckTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-limiter")
        {
            KernelLimiterTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-predict")
        {
            KernelConveyorTool.Run("predict", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-once")
        {
            KernelConveyorTool.Run("once", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--sass-probe")
        {
            SassProbeTool.Run(args.Skip(1).ToArray());
            return;
        }
        if (args.Length > 0 && args[0] == "--sass-learn")
        {
            SassLearnTool.Run(args.Skip(1).ToArray());
            return;
        }
        if (args.Length > 0 && args[0] == "--kernel-elementwise")
        {
            KernelElementwiseTool.Run(args.Skip(1).ToArray());
            return;
        }
        if (args.Length > 0 && args[0] == "--kernel-routes")
        {
            KernelRouteTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-incumbent")
        {
            KernelConveyorTool.Run("incumbent", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-static-rows")
        {
            KernelConveyorTool.Run("static-rows", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-dump")
        {
            KernelConveyorTool.Run("dump", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-family-gate")
        {
            KernelFamilyGateTool.Run(args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-verify")
        {
            KernelConveyorTool.Run("verify", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-release")
        {
            KernelConveyorTool.Run("release", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--kernel-bench")
        {
            KernelConveyorTool.Run("bench", args.Skip(1).ToArray());
            return;
        }

        if (args.Length > 0 && args[0] == "--bench-calibrate")
        {
            BenchmarkCalibrationExperiment.Run();
            return;
        }

        if (args.Length > 0 && args[0] == "--codegen-bakeoff")
        {
            CodegenBakeOffExperiment.Run();
            return;
        }

        if (args.Length > 0 && args[0] == "--direct-ptx-convolution")
        {
            bool includeExternal = !args.Contains("--no-external", StringComparer.Ordinal);
            DirectPtxConvolutionExperiment.Run(includeExternal);
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-convolution-resnet")
        {
            bool includeExternal = !args.Contains("--no-external", StringComparer.Ordinal);
            DirectPtxConvolutionResnetExperiment.Run(includeExternal);
            return;
        }
        if (args.Length > 0 && args[0] == "--export-direct-ptx-convolution-cubins")
        {
            string outputDirectory = args.Length > 1
                ? args[1]
                : Path.Combine("src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA", "Ptx", "Artifacts", "sm86", "convolution");
            DirectPtxConvolutionArtifactTool.Run(outputDirectory);
            return;
        }
        if (args.Length > 0 && args[0] == "--verify-direct-ptx-convolution-cubins")
        {
            string artifactDirectory = args.Length > 1
                ? args[1]
                : Path.Combine("src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA", "Ptx", "Artifacts", "sm86", "convolution");
            DirectPtxConvolutionArtifactTool.Verify(artifactDirectory);
            return;
        }
        if (args.Length > 0 && args[0] == "--audit-direct-ptx-convolution-sass")
        {
            if (args.Length < 2)
                throw new ArgumentException("Pass the absolute nvdisasm executable path.");
            string artifactDirectory = args.Length > 2
                ? args[2]
                : Path.Combine("src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA", "Ptx", "Artifacts", "sm86", "convolution");
            string evidenceDirectory = args.Length > 3
                ? args[3]
                : Path.Combine("artifacts", "direct-ptx", "convolution", "sass");
            DirectPtxSassAuditTool.Run(args[1], artifactDirectory, evidenceDirectory,
                "convolution-cubins.tsv", "convolution-sass-audit.tsv", "convolution");
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-external-gpu-baselines")
        {
            DirectPtxExternalBaselines.Run();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-attention")
        {
            DirectPtxProfileTarget.RunAttention();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-residual-rmsnorm")
        {
            DirectPtxProfileTarget.RunResidualRmsNorm();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-residual-layernorm-gelu")
        {
            DirectPtxProfileTarget.RunResidualLayerNormGelu();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-normalization")
        {
            DirectPtxProfileTarget.RunNormalization();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-geglu")
        {
            DirectPtxProfileTarget.RunGeGlu();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-geglu-backward")
        {
            DirectPtxProfileTarget.RunGeGluBackward();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-fused-linear")
        {
            DirectPtxProfileTarget.RunFusedLinear();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-dense-linear")
        {
            DirectPtxProfileTarget.RunDenseLinear();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-mixed-linear")
        {
            DirectPtxProfileTarget.RunMixedLinear();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-mixed-linear-m16")
        {
            DirectPtxProfileTarget.RunMixedLinearM16();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-w8a8-linear")
        {
            DirectPtxProfileTarget.RunW8A8Linear();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-decode")
        {
            DirectPtxProfileTarget.RunDecode();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-paged-prefill")
        {
            DirectPtxProfileTarget.RunPagedPrefill();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-attention-backward")
        {
            DirectPtxProfileTarget.RunAttentionBackward();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-flash-attention-backward")
        {
            DirectPtxProfileTarget.RunFlashAttentionBackward();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-qkv-rope-cache")
        {
            DirectPtxProfileTarget.RunQkvRopeCache();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-vision-box-iou")
        {
            DirectPtxProfileTarget.RunVisionBoxIou();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-rng-dropout")
        {
            DirectPtxProfileTarget.RunRngDropout();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-rng-stochastic")
        {
            DirectPtxProfileTarget.RunRngStochastic();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-global-avgpool")
        {
            DirectPtxProfileTarget.RunGlobalAvgPool();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-complex-multiply")
        {
            DirectPtxProfileTarget.RunComplexMultiply();
            return;
        }
        if (args.Length > 0 && args[0] == "--direct-ptx-profile-convolution")
        {
            DirectPtxProfileTarget.RunConvolution();
            return;
        }
        if (args.Length > 1 && args[0] == "--direct-ptx-verify-ncu")
        {
            DirectPtxProfileTarget.VerifyNcuCsv(args[1]);
            return;
        }

        // Run quick performance test first for immediate feedback
        if (args.Length == 0 || args[0] == "--quick")
        {
            QuickPerformanceTest.Run();
            return;
        }

        if (args[0] == "--video-warp")
        {
            BenchmarkRunner.Run<VideoWarpBenchmarks>(BenchConfig);
            return;
        }

        // #209 close-parity: A/B test the Conv3x3Stride1 variants
        // (per-channel, 2-oc-blocked, 4-oc-blocked) on shared shapes
        // in the same process. Faster turnaround than full BDN.
        if (args[0] == "--ab-conv2d")
        {
            Conv2DAbBench.Run();
            return;
        }

        // Head-to-head of the CPU parallel-dispatch primitives (Parallel.For vs
        // LightweightParallel vs ParallelForOrSerial) to pick the superior one
        // for replacing bare Parallel.For at layer call sites.
        if (args[0] == "--ab-parallel")
        {
            ParallelPrimitiveBench.Run();
            return;
        }

        if (args[0] == "--ab-parallel-cpu")
        {
            ParallelPrimitiveBench.CpuBurn();
            return;
        }

        // Issue #436: the AiDotNet side of tools/AisEvalH2H/driver.py, the paired, interleaved head-to-head against real
        // PyTorch at its best CPU settings (stdin/stdout command server).
        if (args[0] == "--aiseval-lstm-probe")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.LstmFusionProbe.Run();
            return;
        }

        if (args[0] == "--aiseval-mha-probe")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.MhaFusionProbe.Run();
            return;
        }

        if (args[0] == "--aiseval-mlp-probe")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.MlpFusionProbe.Run();
            return;
        }

        if (args[0] == "--aiseval-h2h-serve")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalH2HServer.Run();
            return;
        }

        // Issue #436: same-machine head-to-head of the fused inference
        // primitives (MLP / MHA / LSTM) vs TorchSharp at the AIsEval shapes.
        // Win = AiDotNet p95 < PyTorch median.
        if (args[0] == "--ab-aiseval-h2h")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.Run();
            return;
        }

        if (args[0] == "--ab-aiseval-diag")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.Diag();
            return;
        }

        if (args[0] == "--ab-mlp-gemm")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.MlpGemmSweep.Run();
            return;
        }

        // #475 medium-axis routing A/B — forced M/N/2D vs the live heuristic
        // on the diffusion FP32 shapes, full DOP, deterministic. (--ab-axis-routing)
        if (args[0] == "--ab-axis-routing")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.Run();
            return;
        }

        // Single-thread GEMM profile repro for PerfView CPU-counter sampling.
        // --profile-gemm-st [seconds=25] [shape=ffn-up|ffn-big|square|attn|medium]
        if (args[0] == "--profile-gemm-st")
        {
            int secs = args.Length > 1 && int.TryParse(args[1], out var s) ? s : 25;
            string shape = args.Length > 2 ? args[2] : "ffn-up";
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.ProfileSingleThread(secs, shape);
            return;
        }

        // Multi-thread GEMM profile (GF/s + busy-core utilization) + PerfView PMU repro.
        // --profile-gemm-mt [seconds=20] [shape=ffn-up|ffn-big|square|attn|medium]
        if (args[0] == "--profile-gemm-mt")
        {
            int secs = args.Length > 1 && int.TryParse(args[1], out var s) ? s : 20;
            string shape = args.Length > 2 ? args[2] : "ffn-up";
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.ProfileMultiThread(secs, shape);
            return;
        }

        // #475 machine-code macro-kernel A/B (RyuJIT off the hot path). (--ab-macro)
        if (args[0] == "--ab-macro")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.MacroAb();
            return;
        }

        // #475 Phase 0a: FP32 panel K-unroll sweep (4/8/2/6). (--ab-kunroll)
        if (args[0] == "--ab-kunroll")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.KUnrollSweep();
            return;
        }

        // #475 Phase 1: JIT specialized FP32 GEMM A/B vs OpenBLAS (small/medium). (--ab-jit)
        if (args[0] == "--ab-jit")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.JitAb();
            return;
        }

        // #475 medium/large blocking sweep vs OpenBLAS P/Q/R. (--ab-blocking)
        if (args[0] == "--ab-blocking")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.BlockingSweep();
            return;
        }

        // #475 thread-scaling curve (DOP 1..32) vs OpenBLAS. (--ab-scaling)
        if (args[0] == "--ab-scaling")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.ScalingSweep();
            return;
        }

        // #85 GotoGemm RunParallel vs N-axis (thin-M shared-A) routing A/B. (--ab-goto-vs-naxis)
        if (args[0] == "--ab-goto-vs-naxis")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.GotoVsNaxisSweep();
            return;
        }

        // #90 N-axis shared-A + M-tail (m%6!=0 DiT shapes) vs per-tile GotoGemm. (--ab-naxis-mtail)
        if (args[0] == "--ab-naxis-mtail")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.NaxisMTailSweep();
            return;
        }

        // #85 CCX pool (barriers) vs RunParallel (barrier-free) on balanced shapes. (--ab-ccx-vs-rp)
        if (args[0] == "--ab-ccx-vs-rp")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.CcxVsRunParallelSweep();
            return;
        }

        // #85 CCX spin-barrier vs .NET Barrier (forced CCX, bit-exact + perf). (--ab-spinbar)
        if (args[0] == "--ab-spinbar")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.SpinBarrierSweep();
            return;
        }

        // #85 CCX 2D kc blocking sweep (forced CCX). (--ab-ccx-block)
        if (args[0] == "--ab-ccx-block")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.CcxBlockingSweep();
            return;
        }

        // #85 N-axis macro-kernel (asm Mr-sweep) vs managed loop, multi-thread. (--ab-macro-mt)
        if (args[0] == "--ab-macro-mt")
        {
            AiDotNet.Tensors.Benchmarks.AxisRoutingAbBench.MacroMtSweep();
            return;
        }

        if (args[0] == "--ab-aiseval-dopsweep")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.DopSweep();
            return;
        }

        if (args[0] == "--ab-gemm-dop")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GemmDopSweep();
            return;
        }

        if (args[0] == "--ab-gemm-block")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GemmBlockingSweep();
            return;
        }

        if (args[0] == "--ab-gemm-dopfine")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GemmDopFine();
            return;
        }

        if (args[0] == "--ab-gemm-pack")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GemmPackProfile();
            return;
        }

        if (args[0] == "--ab-gemm-tile")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GemmTileBakeoff();
            return;
        }

        if (args[0] == "--ab-goto-gemm")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GotoGemmBench();
            return;
        }

        if (args[0] == "--ab-goto-par")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GotoGemmParBench();
            return;
        }

        if (args[0] == "--cpu-topology")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.CpuTopologyProbe();
            return;
        }

        if (args[0] == "--ab-ccx")
        {
            AiDotNet.Tensors.Benchmarks.CcxGemmBench.Bench();
            return;
        }

        if (args[0] == "--ab-prod")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GotoProductionBench();
            return;
        }

        if (args[0] == "--ab-bf16")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GotoBf16Bench();
            return;
        }

        if (args[0] == "--ab-strassen")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.GotoStrassenBench();
            return;
        }

        if (args[0] == "--ab-mlp-block")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.MlpBlockBench();
            return;
        }

        if (args[0] == "--ab-shortm")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.ShortMBench();
            return;
        }

        if (args[0] == "--sgemm-tile")
        {
            SgemmTileTool.Run(args);
            return;
        }

        if (args[0] == "--profile-gemm")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.ProfileGemm();
            return;
        }

        if (args[0] == "--ab-pool-wiring")
        {
            AiDotNet.Tensors.Benchmarks.PyTorchComparison.AisEvalHeadToHeadBench.PoolWiringBench();
            return;
        }

        // Softmax<double> micro-benchmark — same-process measurement
        // for the new SoftmaxRowDoubleUnsafe SIMD kernel.
        if (args[0] == "--ab-softmax-double")
        {
            Conv2DAbBench.RunSoftmaxDouble();
            return;
        }

        if (args[0] == "--ab-attention-qkt")
        {
            Conv2DAbBench.RunAttentionQkt();
            return;
        }

        if (args[0] == "--ab-layernorm")
        {
            Conv2DAbBench.RunLayerNorm();
            return;
        }

        if (args[0] == "--ab-matmul")
        {
            Conv2DAbBench.RunMatMul();
            return;
        }

        // #1432: VGG-16's 3x3 convolutions on OpenCL, the forward slot's pick against every candidate (paired).
        if (args[0] == "--gpu-vgg-f43-stages")
        {
            GpuVggConvBench.RunF43Stages();
            return;
        }

        if (args[0] == "--gpu-vgg-convs")
        {
            GpuVggConvBench.Run(args.Skip(1).ToArray());
            return;
        }

        if (args[0] == "--ab-conv2d-double")
        {
            Conv2DAbBench.RunConv2DDouble();
            return;
        }

        // #415 Phase F: same-process FP64 Conv2D backward probe at the 9
        // ResNet50/VGG16 shapes from the issue. Quick-feedback sibling of
        // the BDN-driven Conv2DBackwardDoubleBenchmarks.cs.
        if (args[0] == "--ab-conv2d-backward-double")
        {
            Conv2DAbBench.RunConv2DBackwardDouble();
            return;
        }

        if (args[0] == "--ab-binary-ops")
        {
            Conv2DAbBench.RunBinaryOps();
            return;
        }

        // Sub-G worst-loss diagnostic: identify which strategy/thread count
        // gives best BlasManaged perf for the 64×64×64 FP64 shape.
        if (args[0] == "--ab-blas-small-square-fp64")
        {
            Conv2DAbBench.RunBlasSmallSquareFp64();
            return;
        }

        // Sub-G #375 Layer D — differentiator benchmarks (structural wins PyTorch
        // can't match). Each runs standalone; the cold-start child workload is
        // dispatched via --cold-start-aidotnet.
        if (args[0] == "--cold-start-aidotnet")
        {
            Environment.Exit(PyTorchComparison.ColdStartBench.RunAiDotNetWorkload());
        }
        if (args[0] == "--cold-start")
        {
            PyTorchComparison.ColdStartBench.Run();
            return;
        }
        if (args[0] == "--determinism-bench")
        {
            PyTorchComparison.DeterminismBench.Run();
            return;
        }
        if (args[0] == "--per-call-threads")
        {
            PyTorchComparison.PerCallThreadsBench.Run();
            return;
        }
        if (args[0] == "--frozen-weight-inference")
        {
            PyTorchComparison.FrozenWeightInferenceBench.Run();
            return;
        }
        if (args[0] == "--pytorch-headtohead")
        {
            string outPath = args.Length > 1 ? args[1] : "artifacts/perf/pytorch-comparison.md";
            PyTorchComparison.HeadToHeadCatalogBench.Run(outPath);
            return;
        }
        if (args[0] == "--investigate-gap")
        {
            PyTorchComparison.GapInvestigationBench.Run();
            return;
        }
        if (args[0] == "--cache-probe")
        {
            PyTorchComparison.GapInvestigationBench.CacheProbe();
            return;
        }
        if (args[0] == "--hybrid-lever-check")
        {
            PyTorchComparison.GapInvestigationBench.LeverCheck();
            return;
        }
        if (args[0] == "--prewarm-autotune")
        {
            PyTorchComparison.GapInvestigationBench.PrewarmAutotune();
            return;
        }
        if (args[0] == "--selectstrategy-hotpath")
        {
            PyTorchComparison.GapInvestigationBench.SelectStrategyHotPath();
            return;
        }
        if (args[0] == "--decide-hotpath")
        {
            PyTorchComparison.GapInvestigationBench.DecideHotPath();
            return;
        }
        if (args[0] == "--hybrid-win")
        {
            PyTorchComparison.GapInvestigationBench.HybridWin();
            return;
        }

        // Issue #403 Phase A.3: per-substep allocation profile + shape catalog
        // for one pass through the DCGAN-step probe substeps. Cheap to run
        // (one call per substep) so reviewers can compare alloc shape against
        // the issue's hypothesis without spinning up a full BDN run.
        if (args[0] == "--dcgan-probe")
        {
            var profile = DCGANStepProbe.RunAllocationProfile();
            Console.WriteLine(profile.Format());

            Console.WriteLine();
            var timing = DCGANStepProbe.RunWallClockProfile();
            Console.WriteLine(timing.Format());

            Console.WriteLine();
            Console.WriteLine(DCGANStepProbe.RunBareGemmProbe());

            Console.WriteLine();
            Console.WriteLine(DCGANStepProbe.RunBackwardInputBreakdown());

            Console.WriteLine();
            Console.WriteLine(DCGANStepProbe.RunBackwardKernelBreakdown());

            Console.WriteLine();
            Console.WriteLine(DCGANStepProbe.RunForwardBreakdown());

            Console.WriteLine();
            Console.WriteLine(DCGANStepProbe.RunConvGemmStrategySweep());

            Console.WriteLine();
            Console.WriteLine(DCGANStepProbe.RunMachineKernelCrossover());

            Console.WriteLine();
            using (var shapes = new AiDotNet.Tensors.Helpers.ShapeInstrumenter())
            {
                var probe = new DCGANStepProbe();
                probe.Setup();
                probe.Conv2DForward_Fp64();
                probe.Conv2DBackwardInput_Fp64();
                probe.Conv2DBackwardKernel_Fp64();
                probe.BatchNormForward_Fp64();
                probe.BatchNormBackward_Fp64();
                shapes.PrintCatalog();
            }
            return;
        }

#if NET8_0_OR_GREATER
        // Issue #294 acceptance criterion #6: PyTorch CPU parity
        // benchmark — matmul, FlashAttention, LayerNorm, BCE
        // forward+backward. Drives Python subprocess via
        // PythonBaselineRunner; if torch isn't installed, prints
        // AiDotNet timings only as a regression baseline.
        if (args[0] == "--pytorch-parity")
        {
            Issue294PyTorchParityBenchmark.Run();
            return;
        }
#endif

        // PR #319 grain-size migration regression check (wall-clock harness).
        if (args[0] == "--pr319-grain")
        {
            PR319GrainSizeHarness.Run();
            return;
        }

        // SimdKernels.DivideScalar: true division vs the reciprocal multiply it replaced.
        if (args[0] == "--divide-scalar")
        {
            BenchmarkRunner.Run<DivideScalarBenchmarks>(BenchConfig);
            return;
        }

        // Run full BenchmarkDotNet suite if requested
        if (args[0] == "--full")
        {
            var summary = BenchmarkRunner.Run<TrigonometricOperatorBenchmarks>();
            return;
        }

        // Run linear algebra benchmarks
        // Subset of the linear-algebra suites: --linalg-filter "*VectorScalar*" (BenchmarkDotNet glob on the full name)
        if (args[0] == "--linalg-filter" && args.Length > 1)
        {
            var filtered = BenchConfig.AddFilter(new BenchmarkDotNet.Filters.GlobFilter(args.Skip(1).ToArray()));
            BenchmarkRunner.Run<LinearAlgebraBenchmarks>(filtered);
            BenchmarkRunner.Run<SmallMatrixBenchmarks>(filtered);
            BenchmarkRunner.Run<ElementWiseBenchmarks>(filtered);
            return;
        }

        if (args[0] == "--linalg")
        {
            BenchmarkRunner.Run<LinearAlgebraBenchmarks>(BenchConfig);
            BenchmarkRunner.Run<SmallMatrixBenchmarks>(BenchConfig);
            BenchmarkRunner.Run<ElementWiseBenchmarks>(BenchConfig);
            RunManifest.Write("linalg", "NumSharp", "MathNet.Numerics");
            return;
        }

        if (args[0] == "--cpu-matmul")
        {
            CpuMatMulDiagnostics.Run();
            return;
        }

        // Sub-S (#409) Phase S.1 — microkernel-only GFLOPS harness.
        if (args[0] == "--microkernel-gflops")
        {
            MicrokernelGflopsBench.Run();
            return;
        }

        // Sub-S (#409) S.4 — single-process microkernel correctness verify (vs scalar
        // reference). Runs fast under Intel SDE so the avx512-verify CI can check the
        // AVX-512 kernels by emulation on runners without AVX-512 hardware. Exit 1 on
        // any mismatch so the CI step fails.
        if (args[0] == "--verify-microkernels")
        {
            Environment.Exit(MicrokernelGflopsBench.Verify() ? 0 : 1);
        }

        // #378 AVX-512-BF16 Phase 1 — verify the emitted VDPBF16PS machine code. Run under
        // Intel SDE (`sde64 -spr -- dotnet ... --verify-vdpbf16`) on a non-AVX-512-BF16 host;
        // exits non-zero on a mismatch so a CI step can gate on it.
        if (args[0] == "--verify-vdpbf16")
        {
            Environment.Exit(MicrokernelGflopsBench.VerifyVdpbf16() ? 0 : 1);
        }

        // #378 AVX-512-BF16 Phase 2 — verify the full BF16 GEMM machine-code microkernel end to
        // end (tiling + ragged edges). Run under Intel SDE; exits non-zero on a mismatch.
        if (args[0] == "--verify-bf16gemm")
        {
            Environment.Exit(MicrokernelGflopsBench.VerifyBf16Gemm() ? 0 : 1);
        }

        // #380 AMX Phase 1 — verify a single tdpbf16ps tile op. Run under Intel SDE
        // (`sde -spr -- dotnet ... --verify-amx-tile`); exits non-zero on a mismatch.
        if (args[0] == "--verify-amx-tile")
        {
            Environment.Exit(MicrokernelGflopsBench.VerifyAmxTile() ? 0 : 1);
        }

        // #380 AMX Phase 2 — verify the full tiled AMX GEMM (ragged tiling + K accumulation).
        // Run under Intel SDE; exits non-zero on a mismatch.
        if (args[0] == "--verify-amx-gemm")
        {
            Environment.Exit(MicrokernelGflopsBench.VerifyAmxGemm() ? 0 : 1);
        }

        // #380 AMX INT8 — verify a single tdpbssd (int8→int32) tile op. Run under Intel SDE.
        if (args[0] == "--verify-amx-int8")
        {
            Environment.Exit(MicrokernelGflopsBench.VerifyAmxInt8Tile() ? 0 : 1);
        }

        // #380 AMX detection — read CPUID.(7,0):EDX AMX bits via emitted machine code. Under
        // `sde -spr` all AMX bits are set (exit 0); on a bare non-AMX host they aren't (exit 1).
        if (args[0] == "--verify-amx-cpuid")
        {
            Environment.Exit(MicrokernelGflopsBench.VerifyAmxCpuid() ? 0 : 1);
        }

#if !NET462
        // Run cuBLAS vs DirectGpu GEMM benchmark
        if (args[0] == "--cublas")
        {
            CuBlasGemmBenchmark.Run();
            return;
        }

        // Run OpenCL GEMM benchmark (AMD/Intel GPUs)
        if (args[0] == "--opencl")
        {
            OpenClGemmBenchmark.Run();
            return;
        }

        // Run CLBlast vs AiDotNet OpenCL comparison benchmark
        if (args[0] == "--clblast")
        {
            ClBlastBenchmark.Run();
            return;
        }

        // Run DirectGpu comprehensive benchmark (all 10 optimizations)
        if (args[0] == "--directgpu")
        {
            DirectGpuGemmBenchmark.RunComprehensive();
            return;
        }

        if (args[0] == "--gpu-precision-evidence")
        {
            Environment.ExitCode = GpuPrecisionEvidence.Run(args);
            return;
        }

        // GPU activation benchmarks (ReLU, Sigmoid, Tanh, GELU, Softmax)
        if (args[0] == "--activation")
        {
            GpuActivationBenchmark.Run();
            return;
        }

        // GPU normalization benchmarks (BN, LN, GN, IN, RmsNorm)
        if (args[0] == "--norm")
        {
            GpuNormalizationBenchmark.Run();
            return;
        }

        // GPU attention benchmarks (FlashAttention, ScaledDotProduct)
        if (args[0] == "--attn")
        {
            GpuAttentionBenchmark.Run();
            return;
        }

        // GPU convolution benchmarks (Conv2D, Depthwise)
        if (args[0] == "--conv")
        {
            GpuConvolutionBenchmark.Run();
            return;
        }

        // Capture full baseline to CSV for A/B testing across phases
        if (args[0] == "--baseline")
        {
            string phase = args.Length > 1 ? args[1] : "phase0";
            string? csvPath = args.Length > 2 ? args[2] : null;
            GpuBaselineResults.CaptureBaseline(phase, csvPath);
            return;
        }

        // Compare two baseline CSVs for regressions
        if (args[0] == "--compare")
        {
            if (args.Length < 3)
            {
                Console.WriteLine("Usage: --compare <before.csv> <after.csv>");
                return;
            }
            GpuBaselineResults.CompareBaselines(args[1], args[2]);
            return;
        }

#if NET7_0_OR_GREATER
        // WebGPU fused Meshgrid2D against the composed route, on Dawn (#924)
        if (args[0] == "--webgpu-meshgrid2d-dawn")
        {
            Environment.ExitCode = WebGpuMeshgrid2DDawnExperiment.Run();
            return;
        }
#endif

        // Vulkan fused Meshgrid2D against the composed route (#923)
        if (args[0] == "--vulkan-meshgrid2d")
        {
            Environment.ExitCode = VulkanMeshgrid2DExperiment.Run();
            return;
        }

        // #1353 persistent fused ResNet basic block against the unfused engine route (CUDA)
        if (args[0] == "--fused-basic-block")
        {
            Environment.ExitCode = FusedBasicBlockExperiment.Run();
            return;
        }
        // Metal fused Meshgrid2D against the composed route (#921)
        if (args[0] == "--metal-meshgrid2d")
        {
            Environment.ExitCode = MetalMeshgrid2DExperiment.Run();
            return;
        }

        if (args[0] == "--squash-strided-promotion-gate")
        {
            Environment.ExitCode = SquashStridedPromotionGate.Run();
            return;
        }

        // Per-call cost of the Vulkan ops with an optional operand when it is left out (max pooling without indices)
        if (args[0] == "--vulkan-optional-binding")
        {
            var vb = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            if (!vb.Initialize()) { Console.WriteLine("No Vulkan device."); Environment.ExitCode = 1; return; }
            foreach (var (b, c, hw) in new[] { (1, 16, 32), (8, 64, 56), (32, 64, 112) })
            {
                int o = hw / 2, total = b * c * o * o;
                using var x = vb.AllocateBuffer(new float[b * c * hw * hw]);
                using var y = vb.AllocateBuffer(total);
                using var idx = vb.AllocateIntBuffer(total);
                double Time(AiDotNet.Tensors.Engines.DirectGpu.IGpuBuffer? indices)
                {
                    for (int i = 0; i < 200; i++) vb.MaxPool2D(x, y, indices, b, c, hw, hw, o, o, 2, 2, 2, 2, 0, 0);
                    var samples = new double[9];
                    for (int s = 0; s < samples.Length; s++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        for (int i = 0; i < 300; i++) vb.MaxPool2D(x, y, indices, b, c, hw, hw, o, o, 2, 2, 2, 2, 0, 0);
                        samples[s] = sw.Elapsed.TotalMilliseconds * 1000 / 300;
                    }
                    Array.Sort(samples);
                    return samples[samples.Length / 2];
                }
                double without = Time(null), with = Time(idx), without2 = Time(null);
                Console.WriteLine($"MAXPOOL2D [{b},{c},{hw},{hw}] out={total} no-indices={without:F1}us with-indices={with:F1}us no-indices(again)={without2:F1}us");
            }
            return;
        }

        // A forward that keeps its intermediates alive until it ends, with no gradient tape: how many driver
        // allocations it pays per forward, and whether device buffers pile up, as the loop runs
        if (args[0] == "--vulkan-forward-lifetime")
        {
            var vb = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            if (!vb.Initialize()) { Console.WriteLine("No Vulkan device."); return; }
            AiDotNet.Tensors.Engines.IEngine eng = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine(new AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngine(vb));
            int depth = args.Length > 1 ? int.Parse(args[1]) : 60;
            int forwards = args.Length > 2 ? int.Parse(args[2]) : 400;
            var a = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 64, 64 });
            var b = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 64, 64 });
            for (int i = 0; i < a.Length; i++) { a[i] = (i % 7) * 0.01f; b[i] = 0.5f; }
            var ga = eng.TensorAdd(a, b);
            var gb = eng.TensorMultiply(a, b);
            var pool = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanGpuBuffer.Pool;
            [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
            void Forward()
            {
                var live = new List<AiDotNet.Tensors.LinearAlgebra.Tensor<float>>(depth);
                var x = ga;
                for (int i = 0; i < depth; i++)
                {
                    x = (i % 3) switch { 0 => eng.TensorAdd(x, gb), 1 => eng.ReLU(x), _ => eng.TensorMultiply(x, gb) };
                    live.Add(x);
                }
                GC.KeepAlive(live);
            }
            int block = forwards / 8;
            for (int k = 0; k < 8; k++)
            {
                long d0 = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanGpuBuffer.DriverAllocations;
                int g0 = GC.CollectionCount(0), g1 = GC.CollectionCount(1), g2 = GC.CollectionCount(2);
                var sw = System.Diagnostics.Stopwatch.StartNew();
                for (int f = 0; f < block; f++) Forward();
                double ms = sw.Elapsed.TotalMilliseconds / block;
                long d1 = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanGpuBuffer.DriverAllocations;
                Console.WriteLine($"VKFWD depth={depth} forwards {k * block}-{(k + 1) * block - 1}: {ms:F2} ms per forward, {(d1 - d0) / (double)block:F1} driver allocations per forward (total {d1}), pooled {pool.PooledCount}, collections gen0 {GC.CollectionCount(0) - g0} gen1 {GC.CollectionCount(1) - g1} gen2 {GC.CollectionCount(2) - g2}");
            }
            return;
        }

        // Which collection returns a dropped engine result's device buffer to the Vulkan pool
        if (args[0] == "--vulkan-result-lifetime")
        {
            var vb = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            if (!vb.Initialize()) { Console.WriteLine("No Vulkan device."); Environment.ExitCode = 1; return; }
            AiDotNet.Tensors.Engines.IEngine eng = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine(new AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngine(vb));
            var a = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 64, 64 });
            var b = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 64, 64 });
            for (int i = 0; i < a.Length; i++) { a[i] = i; b[i] = 1; }
            var ga = eng.TensorAdd(a, b);
            var gb = eng.TensorMultiply(a, b);
            var pool = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanGpuBuffer.Pool;
            int Settle(int generation)
            {
                GC.Collect(generation, GCCollectionMode.Forced, blocking: true);
                GC.WaitForPendingFinalizers();
                using (vb.AllocateBuffer(3)) { }   // an allocation runs the queued pool returns
                return pool.PooledCount;
            }
            foreach (var (name, op) in new (string, Func<AiDotNet.Tensors.LinearAlgebra.Tensor<float>>)[]
                { ("relu", () => eng.ReLU(ga)), ("add", () => eng.TensorAdd(ga, gb)), ("matmul", () => eng.TensorMatMul(ga, gb)) })
            {
                Settle(2); Settle(2);
                pool.DrainAll();
                for (int round = 0; round < 6; round++)
                {
                    int before = pool.PooledCount, g0 = GC.CollectionCount(0), g1 = GC.CollectionCount(1);
                    int lifeCalls = int.TryParse(Environment.GetEnvironmentVariable("VKLIFE_CALLS"), out int lc) ? lc : 300;
                    for (int i = 0; i < lifeCalls; i++) op();
                    int afterLoop = pool.PooledCount, loopG0 = GC.CollectionCount(0) - g0, loopG1 = GC.CollectionCount(1) - g1;
                    bool gen0Only = Environment.GetEnvironmentVariable("VKLIFE_GEN0_ONLY") == "1";
                    int afterGen0 = Settle(0), afterGen1 = gen0Only ? -1 : Settle(1), afterGen2 = gen0Only ? -1 : Settle(2);
                    Console.WriteLine($"VKLIFE {name} round {round}: pooled before {before}, after {lifeCalls} calls {afterLoop} (gen0 x{loopG0}, gen1 x{loopG1}), after gen0 {afterGen0}, after gen1 {afterGen1}, after gen2 {afterGen2}");
                }
            }
            return;
        }

        if (args[0] == "--vulkan-engine-ops")
        {
            // VKENGINE_NO_MISS_COLLECT=1 answers "a tape is open", which turns the collection on a pool miss off.
            if (Environment.GetEnvironmentVariable("VKENGINE_NO_MISS_COLLECT") == "1")
                AiDotNet.Tensors.Engines.DirectGpu.DeviceMemoryReclaim.TapeOpen = () => true;
            var vb = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            if (!vb.Initialize()) { Console.WriteLine("No Vulkan device."); Environment.ExitCode = 1; return; }
            AiDotNet.Tensors.Engines.IEngine eng = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine(new AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngine(vb));
            foreach (int n in new[] { 64, 1024 })
            {
                var rng = new Random(1);
                var a = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { n, n });
                var b = new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { n, n });
                for (int i = 0; i < a.Length; i++) { a[i] = (float)rng.NextDouble(); b[i] = (float)rng.NextDouble(); }
                double T(string name, Func<AiDotNet.Tensors.LinearAlgebra.Tensor<float>> f, int calls)
                {
                    for (int i = 0; i < 20; i++) f();
                    var samples = new double[int.TryParse(Environment.GetEnvironmentVariable("VKENGINE_SAMPLES"), out int sampleCount) && sampleCount >= 7 ? sampleCount : 7];
                    var trace = new System.Text.StringBuilder();
                    for (int s = 0; s < samples.Length; s++)
                    {
                        int g0 = GC.CollectionCount(0);
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        for (int i = 0; i < calls; i++) f();
                        samples[s] = sw.Elapsed.TotalMilliseconds * 1000 / calls;
                        trace.Append($" {samples[s]:F0}us/gc{GC.CollectionCount(0) - g0}/pool{AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanGpuBuffer.Pool.PooledCount}");
                    }
                    if (Environment.GetEnvironmentVariable("VKENGINE_TRACE") == "1") Console.WriteLine($"  trace {name}:{trace}");
                    Array.Sort(samples);
                    long up = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.Uploads, rb = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.Readbacks;
                    int fb = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.Fallbacks.Length;
                    f();
                    up = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.Uploads - up; rb = AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.Readbacks - rb;
                    Console.WriteLine($"VKENGINE n={n} {name}: median {samples[samples.Length / 2]:F0}us min {samples[0]:F0} max {samples[samples.Length - 1]:F0} (per call: {up} uploads, {rb} readbacks; pooled={AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanGpuBuffer.Pool.PooledCount}; gen0={GC.CollectionCount(0)}; fallbacks={string.Join(",", AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.Fallbacks)})");
                    return samples[samples.Length / 2];
                }
                int calls = n == 64 ? 200 : 30;
                T("add(host,host)", () => eng.TensorAdd(a, b), calls);
                var ga = eng.TensorAdd(a, b);
                var gb = eng.TensorMultiply(a, b);
                T("add(dev,dev)", () => eng.TensorAdd(ga, gb), calls);
                T("mul(dev,dev)", () => eng.TensorMultiply(ga, gb), calls);
                T("relu(dev)", () => eng.ReLU(ga), calls);
                T("matmul(dev,dev)", () => eng.TensorMatMul(ga, gb), n == 64 ? 200 : 10);
                T("softmax(dev)", () => eng.Softmax(ga, -1), calls);
                T("add+relu+add chain", () => eng.TensorAdd(eng.ReLU(eng.TensorAdd(ga, gb)), gb), calls);
            }
            return;
        }

        // Cost of allocating and freeing a Vulkan device buffer, alone and around a small op
        if (args[0] == "--vulkan-alloc")
        {
            var vb = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            if (!vb.Initialize()) { Console.WriteLine("No Vulkan device."); Environment.ExitCode = 1; return; }
            static double Median(Func<double> sample)
            {
                var samples = new double[9];
                for (int s = 0; s < samples.Length; s++) samples[s] = sample();
                Array.Sort(samples);
                return samples[samples.Length / 2];
            }
            foreach (int n in new[] { 16, 4096, 262144, 4194304 })
            {
                using var x = vb.AllocateBuffer(new float[n]);
                for (int i = 0; i < 50; i++) { using var w = vb.AllocateBuffer(n); vb.Abs(x, w, n); }
                const int calls = 200;
                double alloc = Median(() =>
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int i = 0; i < calls; i++) { using var t = vb.AllocateBuffer(n); }
                    return sw.Elapsed.TotalMilliseconds * 1000 / calls;
                });
                double opFresh = Median(() =>
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int i = 0; i < calls; i++) { using var t = vb.AllocateBuffer(n); vb.Abs(x, t, n); }
                    return sw.Elapsed.TotalMilliseconds * 1000 / calls;
                });
                using var reused = vb.AllocateBuffer(n);
                double opReused = Median(() =>
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int i = 0; i < calls; i++) vb.Abs(x, reused, n);
                    return sw.Elapsed.TotalMilliseconds * 1000 / calls;
                });
                Console.WriteLine($"VKALLOC n={n} allocate+free={alloc:F1}us abs-into-new-buffer={opFresh:F1}us abs-into-reused-buffer={opReused:F1}us");
            }
            return;
        }

        // Run the tuned-kernel registry gate on the HIP device and export a shippable profile (#1113)
        if (args[0] == "--hip-tuned-profile")
        {
            HipTunedProfileExperiment.Run(args.Skip(1).ToArray());
            return;
        }

        // Run the tuned-kernel registry gate on the WebGPU device (Dawn) and export a shippable profile
        if (args[0] == "--webgpu-tuned-profile")
        {
            WebGpuTunedProfileExperiment.Run(args.Skip(1).ToArray());
            return;
        }

        // Run the tuned-kernel registry gate on the Vulkan device and export a shippable profile
        if (args[0] == "--vulkan-tuned-profile")
        {
            VulkanTunedProfileExperiment.Run(args.Skip(1).ToArray());
            return;
        }

        // FP16 GEMM against PyTorch on the same CUDA device and precision (#1549)
        if (args[0] == "--fp16-accumulate-vs-torch")
        {
            Fp16AccumulateGemmVsTorchExperiment.Run(args.Skip(1).ToArray());
            return;
        }

        // Run the tuned-kernel registry gate on the Metal device (Apple GPU) and export a shippable profile (#1254)
        if (args[0] == "--metal-tuned-profile")
        {
            MetalTunedProfileExperiment.Run(args.Skip(1).ToArray());
            return;
        }

        // Vulkan row sums: the split path against the one-invocation-per-row kernel (#1157)
        if (args[0] == "--vulkan-sum-axis")
        {
            var vb = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            if (!vb.Initialize()) { Console.WriteLine("No Vulkan device."); return; }
            foreach (var (rows, cols) in new[] { (1, 65_536), (1, 1_000_000), (1, 33_554_432), (4, 1_000_000), (64, 100_000), (2048, 70_000) })
            {
                long total = (long)rows * cols;
                if (total > 150_000_000) continue;
                var data = new float[total];
                var rng = new Random(3);
                for (int i = 0; i < data.Length; i++) data[i] = rng.Next(-7, 9);
                using var input = vb.AllocateBuffer(data);
                using var output = vb.AllocateBuffer(rows);
                double Median(bool split)
                {
                    vb.SplitRowSumsEnabled = split;
                    int calls = total > 4_000_000 ? 3 : 20;
                    for (int i = 0; i < 2; i++) vb.SumAxis(input, output, rows, cols);
                    var samples = new double[9];
                    for (int s = 0; s < samples.Length; s++)
                    {
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        for (int i = 0; i < calls; i++) vb.SumAxis(input, output, rows, cols);
                        samples[s] = sw.Elapsed.TotalMilliseconds / calls;
                    }
                    Array.Sort(samples);
                    Console.WriteLine($"VKSUM {rows}x{cols} {(split ? "split  " : "unsplit")}: median {samples[4]:F3} ms (min {samples[0]:F3}, max {samples[8]:F3})");
                    return samples[4];
                }
                // Interleaved: unsplit, split, unsplit, split.
                double u1 = Median(false), s1 = Median(true), u2 = Median(false), s2 = Median(true);
                vb.SplitRowSumsEnabled = true;
                Console.WriteLine($"VKSUM {rows}x{cols} speedup {Math.Min(u1, u2) / Math.Max(s1, s2):F1}x to {Math.Max(u1, u2) / Math.Min(s1, s2):F1}x");
            }
            return;
        }

        // Vulkan dispatches submitted without waiting against submit-and-wait (#1191)
        if (args[0] == "--vulkan-submit")
        {
            var vb = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            if (!vb.Initialize()) { Console.WriteLine("No Vulkan device."); return; }
            AiDotNet.Tensors.Helpers.Autotune.TunedKernels.TunedKernelPolicy.ModeOverride =
                AiDotNet.Tensors.Helpers.Autotune.TunedKernels.TunedKernelMode.Off;
            foreach (var (rows, cols) in new[] { (64, 64), (256, 256), (1024, 1024) })
            {
                int n = rows * cols;
                var data = new float[n];
                var rng = new Random(5);
                for (int i = 0; i < n; i++) data[i] = (float)rng.NextDouble();
                using var a = vb.AllocateBuffer(data);
                using var b = vb.AllocateBuffer(n);
                // chain: `ops` softmax calls ping-ponging between two buffers, then one wait for all of them
                // read:  the same calls, each followed by a download of its 1-row result (a host read per op)
                var device = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanDevice.Instance;
                // arm 0: submit and wait per op; arm 1: submit per op without waiting; arm 2: coalesced (the default)
                double Median(int arm, int ops, bool readEach)
                {
                    vb.SubmitsWithoutWaiting = arm != 0;
                    device.CoalescedDispatchLimit = arm == 1 ? 1 : AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanDevice.MaxCoalescedDispatches;
                    var samples = new double[9];
                    for (int s = -2; s < samples.Length; s++)
                    {
                        vb.Synchronize();
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        for (int i = 0; i < ops; i++)
                        {
                            if ((i & 1) == 0) vb.Softmax(a, b, rows, cols); else vb.Softmax(b, a, rows, cols);
                            if (readEach) vb.Sum(b, 16);
                        }
                        vb.Synchronize();
                        if (s >= 0) samples[s] = sw.Elapsed.TotalMilliseconds * 1000 / ops;
                    }
                    Array.Sort(samples);
                    return samples[4];
                }
                foreach (int ops in new[] { 1, 8, 64 })
                {
                    // Interleaved: waited, per-op, coalesced, twice.
                    double w1 = Median(0, ops, false), d1 = Median(1, ops, false), c1 = Median(2, ops, false);
                    double w2 = Median(0, ops, false), d2 = Median(1, ops, false), c2 = Median(2, ops, false);
                    Console.WriteLine($"VKSUBMIT {rows}x{cols} chain of {ops}: waited {Math.Min(w1, w2):F1}-{Math.Max(w1, w2):F1} us/op, submitted per op {Math.Min(d1, d2):F1}-{Math.Max(d1, d2):F1} us/op, coalesced {Math.Min(c1, c2):F1}-{Math.Max(c1, c2):F1} us/op");
                }
                {
                    double w1 = Median(0, 16, true), d1 = Median(1, 16, true), c1 = Median(2, 16, true);
                    double w2 = Median(0, 16, true), d2 = Median(1, 16, true), c2 = Median(2, 16, true);
                    Console.WriteLine($"VKSUBMIT {rows}x{cols} op + host read, 16 times: waited {Math.Min(w1, w2):F1}-{Math.Max(w1, w2):F1} us/pair, submitted per op {Math.Min(d1, d2):F1}-{Math.Max(d1, d2):F1} us/pair, coalesced {Math.Min(c1, c2):F1}-{Math.Max(c1, c2):F1} us/pair");
                }
                device.CoalescedDispatchLimit = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanDevice.MaxCoalescedDispatches;
            }
            vb.SubmitsWithoutWaiting = true;
            return;
        }

        // Cost of finding an already-built Vulkan pipeline, which every dispatch pays
        if (args[0] == "--vulkan-pipeline-lookup")
        {
            var vb = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            if (!vb.Initialize()) { Console.WriteLine("No Vulkan device."); Environment.ExitCode = 1; return; }
            var method = typeof(AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend).GetMethod("GetOrCreateGlslPipeline",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                ?? throw new MissingMethodException(nameof(AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend), "GetOrCreateGlslPipeline");
            var lookup = (Func<string, int, uint, AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanComputePipeline?>)Delegate.CreateDelegate(
                typeof(Func<string, int, uint, AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanComputePipeline?>), vb, method);
            foreach (var (name, get, bindings, push) in new (string, Func<string>, int, uint)[]
            {
                ("SoftmaxRows", () => AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanGlslKernels.SoftmaxRows, 2, 8u),
                ("NormalizationForward", () => AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanGlslKernels.NormalizationForward, 8, 32u),
            })
            {
                if (lookup(get(), bindings, push) is null) { Console.WriteLine($"{name}: no pipeline"); continue; }
                const int calls = 200_000;
                var samples = new double[9];
                long allocated = 0;
                for (int s = 0; s < samples.Length; s++)
                {
                    long a0 = GC.GetAllocatedBytesForCurrentThread();
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int i = 0; i < calls; i++) lookup(get(), bindings, push);
                    samples[s] = sw.Elapsed.TotalMilliseconds * 1e6 / calls;
                    allocated = (GC.GetAllocatedBytesForCurrentThread() - a0) / calls;
                }
                Array.Sort(samples);
                Console.WriteLine($"VKLOOKUP {name} ({get().Length} chars): {samples[4]:F0} ns per lookup (min {samples[0]:F0}, max {samples[8]:F0}), {allocated} bytes allocated per lookup");
            }
            return;
        }

        // Run Vulkan backend diagnostics and bottleneck analysis
        if (args[0] == "--vulkan")
        {
            VulkanDiagnosticsBenchmark.Run();
            return;
        }

        // Run GPU memory transfer diagnostics
        if (args[0] == "--memory")
        {
            GpuMemoryDiagnostics.Run();
            return;
        }

        // Run cross-library performance analysis
        if (args[0] == "--crosslib")
        {
            CrossLibraryAnalysis.Run();
            return;
        }

        // Run GPU backend comparison
        if (args[0] == "--backends")
        {
            GpuBackendComparisonBenchmark.Run();
            return;
        }

        // Run full BenchmarkDotNet GPU benchmarks
        if (args[0] == "--vulkan-bench")
        {
            BenchmarkRunner.Run<VulkanBackendBenchmarks>();
            return;
        }

        // Run cross-library GPU BenchmarkDotNet suite
        if (args[0] == "--crosslib-bench")
        {
            BenchmarkRunner.Run<CrossLibraryGpuBenchmarks>();
            return;
        }

        // Run Metal backend diagnostics (macOS only)
        if (args[0] == "--metal")
        {
            MetalDiagnosticsBenchmark.Run();
            return;
        }

        // Run formal Metal backend benchmarks
        if (args[0] == "--metal-bench")
        {
            BenchmarkRunner.Run<MetalBackendBenchmarks>();
            BenchmarkRunner.Run<MetalGemmBenchmarks>();
            return;
        }

        // Run competitive benchmarks vs TorchSharp (GPU)
        if (args[0] == "--vs-torchsharp-gpu")
        {
            BenchmarkRunner.Run<TorchSharpComparisonBenchmarks>(BenchConfig);
            return;
        }

        // Run competitive benchmarks vs TorchSharp (CPU)
        if (args[0] == "--vs-torchsharp-cpu")
        {
            BenchmarkRunner.Run<TorchSharpCpuComparisonBenchmarks>(BenchConfig);
            return;
        }

        // Issue #296 acceptance harness: real-async ChainAsync vs PyTorch
        if (args[0] == "--296-chain")
        {
            BenchmarkRunner.Run<CompiledPlanChainingBenchmarks>(BenchConfig);
            return;
        }

        if (args[0] == "--296-throughput")
        {
            BenchmarkRunner.Run<StreamThroughputBenchmark>(BenchConfig);
            return;
        }

        if (args[0] == "--296-diffusion")
        {
            BenchmarkRunner.Run<DiffusionPipelineBenchmark>(BenchConfig);
            return;
        }

        // Issue #308 acceptance harness: cross-position HRR sequence primitives.
        if (args[0] == "--308-vsa")
        {
            BenchmarkRunner.Run<VsaIssue308Benchmarks>(BenchConfig);
            return;
        }

#if NET8_0_OR_GREATER
        if (args[0] == "--305-init")
        {
            BenchmarkRunner.Run<Issue305FirstForwardInitBenchmarks>(BenchConfig);
            return;
        }

        if (args[0] == "--305-init-gpu")
        {
            Issue305GpuInitBenchmark.Run();
            return;
        }
#endif

        if (args[0] == "--304-gemv")
        {
            Issue304GemvBenchmark.Run();
            return;
        }

        // Run competitive benchmarks vs TensorFlow (GPU)
        if (args[0] == "--vs-tensorflow-gpu")
        {
            BenchmarkRunner.Run<TensorFlowComparisonBenchmarks>(BenchConfig);
            return;
        }

        // Run competitive benchmarks vs TensorFlow (CPU)
        if (args[0] == "--vs-tensorflow-cpu")
        {
            BenchmarkRunner.Run<TensorFlowCpuComparisonBenchmarks>(BenchConfig);
            return;
        }

        // Run competitive benchmarks vs ML.NET (CPU)
        if (args[0] == "--vs-mlnet-cpu")
        {
            BenchmarkRunner.Run<MlNetCpuComparisonBenchmarks>(BenchConfig);
            return;
        }

        // Run TensorWorkspace zero-allocation benchmarks
        if (args[0] == "--workspace")
        {
            BenchmarkRunner.Run<TensorWorkspaceBenchmarks>(BenchConfig);
            return;
        }

        // Run layer-level benchmarks (ResBlock, Attention)
        if (args[0] == "--layers")
        {
            BenchmarkRunner.Run<LayerLevelBenchmarks>(BenchConfig);
            return;
        }

        // Run UNet-scale model benchmarks
        if (args[0] == "--unet")
        {
            BenchmarkRunner.Run<UNetForwardBenchmarks>(BenchConfig);
            return;
        }

        // Run autograd + compiled plan vs PyTorch comparison
        if (args[0] == "--vs-autograd")
        {
            BenchmarkRunner.Run<AutogradComparisonBenchmarks>(BenchConfig);
            return;
        }

        // Run TensorCodec comprehensive vs PyTorch benchmarks (full suite ~40min)
        if (args[0] == "--vs-tensorcodec")
        {
            BenchmarkRunner.Run<TensorCodecVsPyTorchBenchmarks>(BenchConfig);
            return;
        }

        // Run deterministic vs MKL matmul A/B benchmarks (Issue #131 Step 2, ~5-15min)
        if (args[0] == "--vs-deterministic-matmul")
        {
            BenchmarkRunner.Run<DeterministicMatMulBenchmarks>(BenchConfig);
            return;
        }

        // DiT-XL A/B matmul benchmarks: our blocked C# GEMM vs MKL.NET at the exact
        // shapes a DiT-XL forward pass exercises. Used as the acceptance gate for
        // the "finish MKL replacement" feature branch (~10-20min).
        if (args[0] == "--dit-xl-matmul")
        {
            BenchmarkRunner.Run<DitXLMatMulBenchmarks>(BenchConfig);
            return;
        }

        // FP64 companion to --dit-xl-matmul: includes DiT-XL shapes at double
        // precision PLUS the cluster #6 cluster (VGG FC layers, ResNet head /
        // bottleneck shapes, ACEStep MHA + MLP). Stage 0 baseline of the
        // FP64 perf-closure effort. (~15-25min).
        if (args[0] == "--dit-xl-matmul-double")
        {
            BenchmarkRunner.Run<DitXLMatMulDoubleBenchmarks>(BenchConfig);
            return;
        }

        // FP64 Conv2D backward (dW + dX) across the {kernel × stride × padding}
        // matrix that cluster #6 (VGG16 / ResNet50 / DenseNet) exercises at
        // ImageNet input scale. Stage 0 baseline for Stage 1 / 5 / 7 conv work.
        // (~15-30min).
        if (args[0] == "--fused-attention")
        {
            BenchmarkRunner.Run<FusedAttentionBenchmarks>(BenchConfig);
            return;
        }

        if (args[0] == "--conv2d-backward-double")
        {
            BenchmarkRunner.Run<Conv2DBackwardDoubleBenchmarks>(BenchConfig);
            return;
        }

        // #1622 K1/K2: int4 integer GEMM on each instruction set (BenchmarkDotNet, then a plain ABBA run).
        if (args[0] == "--integer-gemm-paths")
        {
            BenchmarkRunner.Run<IntegerGemmPathBenchmarks>(BenchConfig);
            return;
        }

        if (args[0] == "--integer-gemm-paths-abba")
        {
            IntegerGemmPathBenchmarks.RunAbba();
            return;
        }

        // Conv3D backward at four-frame video-diffusion temporal-block shapes.
        // This is the regression surface for the im2col/GEMM dInput and dKernel paths.
        if (args[0] == "--conv3d-backward")
        {
            BenchmarkRunner.Run<Conv3DBackwardBenchmarks>(BenchConfig);
            return;
        }

        // ooples/AiDotNet#1622: softmax / log-softmax / softmax backward over a non-last axis, before vs after.
        if (args[0] == "--inner-axis-softmax")
        {
            BenchmarkRunner.Run<InnerAxisSoftmaxBenchmarks>(BenchConfig);
            return;
        }

        if (args[0] == "--inner-axis-softmax-abba")
        {
            InnerAxisSoftmaxBenchmarks.RunAbba();
            return;
        }

        // FP64 primitive ops (BatchNorm, LayerNorm, Softmax, activations,
        // pools). Stage 0 baseline for Stage 4 SIMD ports of currently-scalar
        // FP64 primitives. (~10-20min).
        if (args[0] == "--fp64-primitives")
        {
            BenchmarkRunner.Run<Fp64PrimitiveBenchmarks>(BenchConfig);
            return;
        }

        // DiT-XL SDPA benchmark: measures ScaledDotProductAttention at the exact
        // 4D shape DiT-XL exercises, to verify the Issue #162 BLAS-backed fast
        // path eliminates the scalar virtual-dispatch wall clock. (~1-2min).
        if (args[0] == "--dit-xl-sdpa")
        {
            BenchmarkRunner.Run<DitXLSdpaBenchmarks>(BenchConfig);
            return;
        }

        // Transformer-FFN matmul suite (Issue #245): covers small-M
        // tall-skinny shapes from ChronosBolt/MOMENT/TimesFM/VisionTS that
        // DiT-XL square benchmarks miss. Acceptance surface for Issues
        // #242/#243/#244 fixes (~8-15min).
        if (args[0] == "--transformer-ffn")
        {
            BenchmarkRunner.Run<TransformerFFNBenchmarks>(BenchConfig);
            return;
        }

        // Run TensorCodec gaps only — focused on operations still losing to PyTorch (~15min)
        if (args[0] == "--vs-tensorcodec-gaps")
        {
            var gapsConfig = ManualConfig.Create(BenchConfig)
                .AddFilter(new BenchmarkDotNet.Filters.SimpleFilter(
                    b => b.Descriptor.WorkloadMethodDisplayInfo.Contains("GELU")
                      || b.Descriptor.WorkloadMethodDisplayInfo.Contains("Log")
                      || b.Descriptor.WorkloadMethodDisplayInfo.Contains("Abs")
                      || b.Descriptor.WorkloadMethodDisplayInfo.Contains("Pow")
                      || b.Descriptor.WorkloadMethodDisplayInfo.Contains("GroupNorm")
                      || b.Descriptor.WorkloadMethodDisplayInfo.Contains("LayerNorm")
                      || b.Descriptor.WorkloadMethodDisplayInfo.Contains("Mean")
                      || b.Descriptor.WorkloadMethodDisplayInfo.Contains("LogSoftmax")
                      || b.Descriptor.WorkloadMethodDisplayInfo.Contains("MLP_MSE")));
            BenchmarkRunner.Run<TensorCodecVsPyTorchBenchmarks>(gapsConfig);
            return;
        }

        // Issue #327 Transformer TrainBatched baseline harness
        if (args[0] == "--327-transformer")
        {
            Issue327TransformerTrainBatchedBenchmark.Run();
            return;
        }

        // Run all competitive benchmarks (TorchSharp, ML.NET, TensorFlow CPU)
        // Run a subset of the competitive suites: --vs-all-filter "*Max*" (BenchmarkDotNet glob on the full name)
        if (args[0] == "--vs-all-filter" && args.Length > 1)
        {
            var filtered = BenchConfig.AddFilter(new BenchmarkDotNet.Filters.GlobFilter(args.Skip(1).ToArray()));
            BenchmarkRunner.Run<TorchSharpCpuComparisonBenchmarks>(filtered);
            BenchmarkRunner.Run<MlNetCpuComparisonBenchmarks>(filtered);
            BenchmarkRunner.Run<TensorFlowCpuComparisonBenchmarks>(filtered);
            return;
        }

        if (args[0] == "--vs-all")
        {
            BenchmarkRunner.Run<TorchSharpCpuComparisonBenchmarks>(BenchConfig);
            BenchmarkRunner.Run<MlNetCpuComparisonBenchmarks>(BenchConfig);
            BenchmarkRunner.Run<TensorFlowCpuComparisonBenchmarks>(BenchConfig);
            RunManifest.Write("vs-all", "TorchSharp", "Microsoft.ML", "TensorFlow.NET");
            return;
        }

#if NET7_0_OR_GREATER
        // Run WebGPU backend diagnostics (browser context)
        if (args[0] == "--webgpu")
        {
            WebGpuDiagnosticsBenchmark.RunAsync().GetAwaiter().GetResult();
            return;
        }

        // Run formal WebGPU backend benchmarks
        if (args[0] == "--webgpu-bench")
        {
            BenchmarkRunner.Run<WebGpuBackendBenchmarks>();
            BenchmarkRunner.Run<WebGpuReductionBenchmarks>();
            return;
        }
#endif

        // Run all GPU backend comparison (Vulkan + Metal + WebGPU)
        if (args[0] == "--all-gpu")
        {
            Console.WriteLine("===========================================");
            Console.WriteLine("ALL GPU BACKENDS COMPREHENSIVE BENCHMARK");
            Console.WriteLine("===========================================");
            Console.WriteLine();

            Console.WriteLine("Running Vulkan diagnostics...");
            VulkanDiagnosticsBenchmark.Run();

            Console.WriteLine("Running Metal diagnostics...");
            MetalDiagnosticsBenchmark.Run();

#if NET7_0_OR_GREATER
            Console.WriteLine("Running WebGPU diagnostics...");
            WebGpuDiagnosticsBenchmark.RunAsync().GetAwaiter().GetResult();
#endif
            return;
        }
#endif

        Console.WriteLine("Usage:");
        Console.WriteLine("  --quick    : Run quick performance validation (default)");
        Console.WriteLine("  --full     : Run full BenchmarkDotNet suite (trigonometric)");
        Console.WriteLine("  --linalg   : Run linear algebra benchmarks vs MathNet.Numerics");
        Console.WriteLine("  --direct-ptx-softmax [operation ...]: exact-shape FP32 row-softmax championship matrix");
        Console.WriteLine("  --cpu-matmul: Run CPU matrix multiply diagnostics");
        Console.WriteLine("  --microkernel-gflops: Microkernel-only GFLOPS vs register-FMA peak (Sub-S #409)");
        Console.WriteLine("  --verify-vdpbf16: Verify emitted VDPBF16PS (run under Intel SDE); exits non-zero on mismatch (#378)");
        Console.WriteLine("  --verify-bf16gemm: Verify the BF16 GEMM microkernel end to end (run under Intel SDE); exits non-zero on mismatch (#378)");
#if !NET462
        Console.WriteLine("  --direct-ptx-attention: Driver-only emitted-PTX Q*K^T vs cuBLAS/current CUDA path");
        Console.WriteLine("  --direct-ptx-fused-attention: Fused PTX QK+softmax+PV championship cell");
        Console.WriteLine("  --direct-ptx-online-attention: Async online S128/D64 GPU championship table");
        Console.WriteLine("  --direct-ptx-gpu-matrix: NVIDIA-only S16/S32/S64/S128 attention matrix");
        Console.WriteLine("  --direct-ptx-fused-linear [runs]: FP32 M=1 linear+bias+GELU championship matrix");
        Console.WriteLine("  --direct-ptx-dense-linear-full [runs] [--no-python] [--only=operation] [--autotune-fp16-m16]: complete #836 resident NVIDIA matrix");
        Console.WriteLine("  --export-direct-ptx-dense-linear-cubins [dir]: link and export exact SM86 cubins");
        Console.WriteLine("  --verify-direct-ptx-dense-linear-cubins [dir]: reject stale/missing dense-linear artifacts");
        Console.WriteLine("  --audit-direct-ptx-dense-linear-sass <nvdisasm> [cubins] [evidence]: reject final-SASS LDL/STL");
        Console.WriteLine("  --direct-ptx-mixed-linear [runs]: FP16 M=1 linear+bias+GELU championship matrix");
        Console.WriteLine("  --direct-ptx-mixed-linear-m16 [runs]: async Tensor Core M=16 championship matrix");
        Console.WriteLine("  --direct-ptx-w8a8-linear [runs]: symmetric W8A8 M=1 linear+bias+GELU championship matrix");
        Console.WriteLine("  --direct-ptx-attention-family [runs]: rectangular MHA/GQA/MQA resident release matrix");
        Console.WriteLine("  --direct-ptx-decode [runs]: dense and paged D64 decode resident release matrix");
        Console.WriteLine("  --direct-ptx-paged-prefill [runs]: causal D64 paged-prefill release matrix");
        Console.WriteLine("  --direct-ptx-attention-backward [runs]: deterministic D64 backward release matrix");
        Console.WriteLine("  --direct-ptx-flash-attention-backward [runs]: D64 Flash recomputation-backward release matrix");
        Console.WriteLine("  --direct-ptx-residual-rmsnorm: second-blueprint fused residual + RMSNorm D64");
        Console.WriteLine("  --direct-ptx-residual-layernorm-gelu [runs]: fused D64 normalization championship matrix");
        Console.WriteLine("  --direct-ptx-normalization [runs] [all|row|row256|row2048|row8192|channel]: issue #838 resident production-route screen");
        Console.WriteLine("  --export-direct-ptx-normalization-cubins [directory]: compile and preserve release SM86 cubins");
        Console.WriteLine("  --audit-direct-ptx-normalization-sass <nvdisasm> [cubins] [evidence]: fail closed on final-SASS local memory");
        Console.WriteLine("  --direct-ptx-geglu [runs]: exact FP32 split-row tanh-GeGLU championship matrix");
        Console.WriteLine("  --direct-ptx-geglu-backward [runs]: exact fused FP32 GeGLU derivative championship");
        Console.WriteLine("  --direct-ptx-swiglu [runs]: exact FP32 split-row SwiGLU forward championship");
        Console.WriteLine("  --direct-ptx-vision-box-iou [runs]: resident pairwise XYXY IoU evidence matrix");
        Console.WriteLine("  --direct-ptx-vision-family [runs] [operation]: resident vision/detection/ROI/geometry evidence matrix");
        Console.WriteLine("  --generate-direct-ptx-attention-offline-cubins <ptxas> <output>: build the release attention cubin set");
        Console.WriteLine("  --kernel-championship: autotune -> fp64 proof -> competitor -> diagnose non-wins");
        Console.WriteLine("  --verify-direct-ptx-attention-offline-cubins <ptxas> <artifacts>: verify release cubin identity");
        Console.WriteLine("  --audit-direct-ptx-attention-offline-sass <nvdisasm> <artifacts> <evidence>: audit final SASS for local memory");
        Console.WriteLine("  --generate-direct-ptx-optimizer-cubins <ptxas> <output>: build the release optimizer cubin set");
        Console.WriteLine("  --verify-direct-ptx-optimizer-cubins <ptxas> <artifacts>: verify release optimizer cubin identity");
        Console.WriteLine("  --audit-direct-ptx-optimizer-sass <nvdisasm> <artifacts> <evidence>: audit final optimizer SASS for local memory");
        Console.WriteLine("  --direct-ptx-convolution [--no-external]: issue #841 fused Conv2D screening harness");
        Console.WriteLine("  --direct-ptx-convolution-resnet [--no-external]: ResNet-class convolution promotion matrix");
        Console.WriteLine("  --export-direct-ptx-convolution-cubins [directory]: compile and preserve release SM86 conv cubin");
        Console.WriteLine("  --verify-direct-ptx-convolution-cubins [directory]: re-emit PTX and fail closed on stale committed cubin identity");
        Console.WriteLine("  --audit-direct-ptx-convolution-sass <nvdisasm> [cubins] [evidence]: fail closed on final-SASS local memory");
        Console.WriteLine("  --direct-ptx-external-gpu-baselines: forced cuDNN/Flash/Math/compiled Python GPU matrix");
        Console.WriteLine("  --direct-ptx-profile-attention: deterministic Nsight Compute attention target");
        Console.WriteLine("  --direct-ptx-profile-residual-rmsnorm: deterministic Nsight Compute fusion target");
        Console.WriteLine("  --direct-ptx-profile-residual-layernorm-gelu: deterministic Nsight normalization target");
        Console.WriteLine("  --direct-ptx-profile-geglu: deterministic Nsight Compute FP32 GeGLU target");
        Console.WriteLine("  --direct-ptx-profile-geglu-backward: deterministic Nsight GeGLU derivative target");
        Console.WriteLine("  --direct-ptx-profile-fused-linear: deterministic Nsight fused-linear target");
        Console.WriteLine("  --direct-ptx-profile-dense-linear: exact-cubin Nsight target for all issue-836 entries");
        Console.WriteLine("  --direct-ptx-profile-mixed-linear: deterministic Nsight FP16 mixed-linear target");
        Console.WriteLine("  --direct-ptx-profile-mixed-linear-m16: deterministic Nsight async MMA target");
        Console.WriteLine("  --direct-ptx-profile-w8a8-linear: deterministic Nsight W8A8 DP4A target");
        Console.WriteLine("  --direct-ptx-profile-decode: deterministic Nsight Compute dense+paged decode target");
        Console.WriteLine("  --direct-ptx-profile-paged-prefill: deterministic Nsight Compute paged-prefill target");
        Console.WriteLine("  --direct-ptx-profile-attention-backward: deterministic Nsight Compute backward target");
        Console.WriteLine("  --direct-ptx-profile-flash-attention-backward: deterministic Nsight Flash-backward target");
        Console.WriteLine("  --direct-ptx-profile-convolution: deterministic Nsight convolution target");
        Console.WriteLine("  --direct-ptx-profile-vision-box-iou: deterministic Nsight Compute vision target");
        Console.WriteLine("  --direct-ptx-verify-ncu <csv>: enforce zero executed spill/local-memory counters");
        Console.WriteLine("  --head-to-head: generated kernels vs the shipped CUDA incumbents");
        Console.WriteLine("  --kernel-oracle: generated-family performance vs spec-derived ceilings");
        Console.WriteLine("       add --catalog to diagnose tuned catalog rows against competitor and counters");
        Console.WriteLine("  --kernel-oracle-incumbents: shipped CUDA kernels vs spec-derived ceilings");
        Console.WriteLine("  --kernel-championship: autotune -> fp64 proof -> competitor -> diagnose non-wins");
        Console.WriteLine("  --kernel-competitor: versioned PyTorch/cuDNN release evidence lane");
        Console.WriteLine("  --kernel-championship: autotune -> fp64 proof -> competitor -> diagnose non-wins");
        Console.WriteLine("  --kernel-identity: print the four-fingerprint autotune identity per catalog kernel");
        Console.WriteLine("  --kernel-arch-validate: assemble catalog PTX for SM80/86/89/90/100/120");
        Console.WriteLine("  --cublas   : Run cuBLAS vs DirectGpu GEMM benchmark");
        Console.WriteLine("  --opencl   : Run OpenCL GEMM benchmark (AMD/Intel GPUs)");
        Console.WriteLine("  --clblast  : Run CLBlast vs AiDotNet OpenCL comparison (AMD/Intel)");
        Console.WriteLine("  --directgpu: Run DirectGpu comprehensive benchmark (all 10 optimizations)");
        Console.WriteLine("  --activation: Run GPU activation benchmarks (ReLU, Sigmoid, Tanh, GELU, Softmax)");
        Console.WriteLine("  --norm      : Run GPU normalization benchmarks (BN, LN, GN, IN, RmsNorm)");
        Console.WriteLine("  --attn      : Run GPU attention benchmarks (FlashAttention, SDPA)");
        Console.WriteLine("  --conv      : Run GPU convolution benchmarks (Conv2D, Depthwise)");
        Console.WriteLine("  --baseline  : Capture full baseline to CSV (--baseline [phase] [csv])");
        Console.WriteLine("  --compare   : Compare baselines (--compare before.csv after.csv)");
        Console.WriteLine("  --dcgan-probe : Run DCGAN step allocation / shape probe (#403 Phase A)");
        Console.WriteLine("  --ab-aiseval-h2h      : AIsEval head-to-head (AiDotNet fused vs TorchSharp)");
        Console.WriteLine("  --ab-aiseval-diag     : AIsEval diagnostics (pooled vs baseline alloc/latency)");
        Console.WriteLine("  --ab-aiseval-dopsweep : AIsEval MaxDOP sweep for MHA/LSTM");
        Console.WriteLine();
        Console.WriteLine("GPU Bottleneck Analysis:");
        Console.WriteLine("  --vulkan   : Run Vulkan backend diagnostics and bottleneck analysis");
        Console.WriteLine("  --vulkan-tuned-profile [out.json] [rounds] : Tune the Vulkan kernel registry and export a profile");
        Console.WriteLine("  --webgpu-tuned-profile [out.json] [rounds] : Tune the WebGPU kernel registry on Dawn and export a profile");
        Console.WriteLine("  --vulkan-meshgrid2d : Time the Vulkan fused Meshgrid2D route against the composed route");
        Console.WriteLine("  --metal-meshgrid2d : Time the Metal fused Meshgrid2D route against the composed route (macOS)");
        Console.WriteLine("  --squash-strided-promotion-gate : #833 squash PTX and #1441 declared strided routes vs NVRTC (CUDA)");
        Console.WriteLine("  --fused-basic-block : Time the #1353 persistent fused ResNet basic block against the unfused route (CUDA)");
        Console.WriteLine("  --webgpu-meshgrid2d-dawn : Time WebGPU's fused Meshgrid2D against the composed route on Dawn");
        Console.WriteLine("  --metal    : Run Metal backend diagnostics (macOS/Apple Silicon)");
        Console.WriteLine("  --webgpu   : Run WebGPU backend diagnostics (browser GPU compute)");
        Console.WriteLine("  --memory   : Run GPU memory transfer diagnostics");
        Console.WriteLine("  --crosslib : Run cross-library performance analysis (MathNet, NumSharp)");
        Console.WriteLine("  --backends : Run GPU backend comparison (OpenCL vs Vulkan)");
        Console.WriteLine("  --all-gpu  : Run ALL GPU backends comparison (Vulkan + Metal + WebGPU)");
        Console.WriteLine();
        Console.WriteLine("BenchmarkDotNet (formal benchmarks):");
        Console.WriteLine("  --vulkan-bench  : Run formal Vulkan backend benchmarks");
        Console.WriteLine("  --metal-bench   : Run formal Metal backend benchmarks (macOS)");
        Console.WriteLine("  --webgpu-bench  : Run formal WebGPU backend benchmarks (.NET 7+)");
        Console.WriteLine("  --crosslib-bench: Run formal cross-library GPU benchmarks");
        Console.WriteLine();
        Console.WriteLine("Competitive Benchmarks vs Other Libraries:");
        Console.WriteLine("  --vs-torchsharp-gpu : AiDotNet GPU vs TorchSharp CUDA");
        Console.WriteLine("  --vs-autograd       : AiDotNet autograd + compiled plan vs PyTorch");
        Console.WriteLine("  --vs-tensorcodec    : TensorCodec comprehensive vs PyTorch (full suite ~40min)");
        Console.WriteLine("  --vs-tensorcodec-gaps: TensorCodec gaps only (ops losing to PyTorch ~15min)");
        Console.WriteLine("  --vs-torchsharp-cpu : AiDotNet CPU vs TorchSharp CPU");
        Console.WriteLine("  --vs-tensorflow-gpu : AiDotNet GPU vs TensorFlow.NET GPU");
        Console.WriteLine("  --vs-tensorflow-cpu : AiDotNet CPU vs TensorFlow.NET CPU");
        Console.WriteLine("  --vs-mlnet-cpu      : AiDotNet CPU vs ML.NET");
        Console.WriteLine("  --vs-all            : Run all CPU competitive benchmarks");
        Console.WriteLine("  --workspace         : Run TensorWorkspace zero-allocation benchmarks");
        Console.WriteLine("  --vs-deterministic-matmul: Deterministic vs non-deterministic SimdGemm on small-model + square shapes (post-MKL-removal both paths are SimdGemm; pair with iter-17 MKL baseline for vs-MKL comparison)");
        Console.WriteLine("  --dit-xl-matmul     : SimdGemm at DiT-XL shapes; compare against docs/mkl-replacement/baseline/baseline-iter17.md for vs-MKL numbers");
        Console.WriteLine("  --dit-xl-matmul-double : FP64 GEMM at DiT-XL + cluster-#6 shapes; Stage 0 baseline (docs/mkl-replacement/PLAN.md)");
        Console.WriteLine("  --fused-attention : #889 attention training step, materialising SDPA vs weightless fused FlashAttention-2 (time + bytes)");
        Console.WriteLine("  --conv2d-backward-double : FP64 Conv2DBackward dW+dX across cluster-#6 shapes; Stage 0 baseline");
        Console.WriteLine("  --conv3d-backward : FP32 Conv3D dInput+dKernel at video-diffusion temporal-block shapes");
        Console.WriteLine("  --integer-gemm-paths : int4 integer GEMM per instruction set (AVX2, AVX-512BW, AVX-VNNI) vs the fp32 int4 fallback");
        Console.WriteLine("  --integer-gemm-paths-abba : the same pairs timed ABBA (A,B,B,A windows), median A/B ratio");
        Console.WriteLine("  --fp64-primitives   : FP64 BN/LN/Softmax/activations/pools; Stage 0 baseline for Stage 4");
        Console.WriteLine("  --inner-axis-softmax : float softmax/log-softmax/backward over axis 0 of [4096, 256], former column loop vs engine");
        Console.WriteLine("  --inner-axis-softmax-abba : the same pairs timed ABBA (A,B,B,A windows), median before/after ratio");
        Console.WriteLine("  --dit-xl-sdpa       : ScaledDotProductAttention at DiT-XL shape [4,16,256,72] (Issue #162 SDPA fix)");
        Console.WriteLine("  --transformer-ffn   : Small-M transformer FFN matmul (Sgemm+Dgemm+batched) — Issue #245 coverage");
        Console.WriteLine();
        Console.WriteLine("A/B microkernel + dispatch benchmarks:");
        Console.WriteLine("  --ab-parallel          : head-to-head of CPU parallel-dispatch primitives (Parallel.For vs LightweightParallel)");
        Console.WriteLine("  --ab-parallel-cpu      : idle-CPU / warm-window simulation for LightweightParallel (AIDOTNET_PPE_WARMWINDOW_US)");
        Console.WriteLine("  --video-warp           : forward-splat flat-storage/batch-parallel benchmark vs former indexer path");
        Console.WriteLine("  --ab-matmul            : A/B GEMM (FP32) across catalog shapes");
        Console.WriteLine("  --ab-conv2d            : A/B Conv2D (FP32)");
        Console.WriteLine("  --ab-conv2d-double     : A/B Conv2D (FP64)");
        Console.WriteLine("  --ab-blas-small-square-fp64 : A/B small-square FP64 GEMM microkernel");
        Console.WriteLine("  --ab-attention-qkt     : A/B attention Q·Kᵀ");
        Console.WriteLine("  --ab-softmax-double    : A/B softmax (FP64)");
        Console.WriteLine("  --ab-layernorm         : A/B LayerNorm");
        Console.WriteLine("  --ab-binary-ops        : A/B elementwise binary ops");
        Console.WriteLine();
        Console.WriteLine("Managed FP32 GEMM (GotoGemm / CCX) A/B + diagnostics:");
        Console.WriteLine("  --ab-prod              : production engine GEMM — per-tile/CCX-1D/CCX-2D vs MKL (warm, interleaved)");
        Console.WriteLine("  --ab-shortm            : short-M GEMM diagnosis (M-sweep, blocking/wrapper/routing/split-K A/B)");
        Console.WriteLine("  --ab-mlp-block         : DiT MLP block (fused+cached) vs torch MKL sequence");
        Console.WriteLine("  --ab-bf16              : bf16-B vs fp32 GEMM (bandwidth experiment)");
        Console.WriteLine("  --ab-strassen          : one-level Strassen vs fp32 vs MKL (large squares)");
        Console.WriteLine("  --ab-gemm-dop          : managed GEMM scaling vs MKL (gap decomposition)");
        Console.WriteLine("  --ab-ccx               : CCX-pinned-pool GEMM prototype (1D/2D)");
        Console.WriteLine("  --profile-gemm         : tight engine.TensorMatMul loop for an external profiler");
        Console.WriteLine("  --cpu-topology         : L3/CCX + NUMA topology (Windows-only)");
        Console.WriteLine();
        Console.WriteLine("#475 medium-axis routing + GEMM-profile A/B (managed BLAS):");
        Console.WriteLine("  --ab-axis-routing      : forced M/N/2D vs the live heuristic vs OpenBLAS (diffusion shapes)");
        Console.WriteLine("  --profile-gemm-st      : single-thread GEMM profile repro (--profile-gemm-st [seconds] [shape])");
        Console.WriteLine("  --profile-gemm-mt      : multi-thread GEMM profile, GF/s + busy-core util (--profile-gemm-mt [seconds] [shape])");
        Console.WriteLine("                           shape = ffn-up|ffn-big|square|attn|medium");
        Console.WriteLine("  --ab-macro             : machine-code macro-kernel A/B (RyuJIT off the hot path)");
        Console.WriteLine("  --ab-kunroll           : FP32 panel K-unroll sweep (4/8/2/6)");
        Console.WriteLine("  --ab-jit               : JIT-specialized FP32 GEMM A/B vs OpenBLAS (small/medium)");
        Console.WriteLine("  --ab-blocking          : medium/large blocking sweep vs OpenBLAS P/Q/R");
        Console.WriteLine("  --ab-scaling           : thread-scaling curve (DOP 1..32) vs OpenBLAS");
        Console.WriteLine("  --ab-goto-vs-naxis     : GotoGemm RunParallel vs N-axis (thin-M shared-A) routing A/B");
        Console.WriteLine("  --ab-ccx-vs-rp         : CCX pool (barriers) vs RunParallel (barrier-free) on balanced shapes");
        Console.WriteLine("  --ab-spinbar           : CCX spin-barrier vs .NET Barrier (forced CCX, bit-exact + perf)");
        Console.WriteLine("  --ab-ccx-block         : CCX 2D kc blocking sweep (forced CCX)");
        Console.WriteLine();
        Console.WriteLine("PyTorch-comparison diagnostics:");
        Console.WriteLine("  --per-call-threads       : Per-call NumThreads sweep vs PyTorch");
        Console.WriteLine("  --frozen-weight-inference: Frozen-weight (pre-packed) inference vs PyTorch");
        Console.WriteLine("  --pytorch-headtohead     : Head-to-head catalog (--pytorch-headtohead [out.md])");
        Console.WriteLine("  --investigate-gap        : Single/multi-thread kernel-gap investigation vs Torch");
        Console.WriteLine("  --cold-start             : Cold-start latency (AiDotNet vs PyTorch subprocess)");
        Console.WriteLine("  --cold-start-aidotnet    : Cold-start latency (AiDotNet only)");
        Console.WriteLine("  --determinism-bench      : Deterministic vs fast-mode reduction cost");
        Console.WriteLine("  --gpu-precision-evidence [size] [iterations] [out.md]: PR #971 type/format/performance evidence");
        Console.WriteLine("  --layers                 : End-to-end layer (Linear/Conv/Norm) microbench");
        Console.WriteLine("  --unet                   : U-Net step microbench");
        Console.WriteLine("  --pr319-grain            : PR #319 grain-size migration regression harness");
#if NET8_0_OR_GREATER
        Console.WriteLine("  --pytorch-parity         : PyTorch CPU parity (matmul/FlashAttn/LayerNorm/BCE fwd+bwd, .NET 8+)");
#endif
        Console.WriteLine();
        Console.WriteLine("Issue #296 acceptance benchmarks (real async ICompiledPlan):");
        Console.WriteLine("  --296-chain         : Single-batch latency vs PyTorch (BS=1/32/128, two-stage Linear→ReLU→Linear)");
        Console.WriteLine("  --296-throughput    : Multi-batch pipelined throughput vs PyTorch (NumBatches=8/32)");
        Console.WriteLine("  --296-diffusion     : 50-step denoising loop vs PyTorch nn.Sequential");
        Console.WriteLine("  --304-gemv          : Issue #304 [N,D]x[D,1] GEMV compiled-cache benchmark vs TorchSharp CPU");
        Console.WriteLine("  --308-vsa           : Cross-position HRR ShiftSlots/HrrBindShifted benchmark");
#if NET8_0_OR_GREATER
        Console.WriteLine("  --305-init          : First-forward weight-init peak benchmark vs old temp+copy and TorchSharp");
        Console.WriteLine("  --305-init-gpu      : GPU random initialization benchmark for Issue #305");
        Console.WriteLine("  --327-transformer   : Issue #327 Transformer TrainBatched d=128/L=4/B=32 baseline harness");
#endif
#endif
    }
}
