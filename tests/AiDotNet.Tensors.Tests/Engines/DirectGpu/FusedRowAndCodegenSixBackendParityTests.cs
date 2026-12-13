// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation.Codegen;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Glsl;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Hip;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Ir;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Msl;
using AiDotNet.Tensors.Engines.Compilation.Codegen.OpenCl;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Wgsl;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
#endif
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

public sealed class FusedRowAndCodegenSixBackendParityTests
{
    [Fact]
    public void AllSixBackends_ImplementAllFusedRowMaskBiasAndCodegenInterfaces()
    {
        var backends = new List<Type>
        {
            typeof(CudaBackend),
            typeof(HipBackend),
            typeof(OpenClBackend),
            typeof(VulkanBackend),
            typeof(MetalBackend),
#if NET7_0_OR_GREATER
            typeof(WebGpuBackend),
#endif
        };

        foreach (var backendType in backends)
        {
            Assert.True(typeof(IFusedRowKernelBackend).IsAssignableFrom(backendType),
                $"{backendType.Name} must implement IFusedRowKernelBackend.");
            Assert.True(typeof(IDevicePredicatedMaskBackend).IsAssignableFrom(backendType),
                $"{backendType.Name} must implement IDevicePredicatedMaskBackend.");
            Assert.True(typeof(IBiasActivationBackend).IsAssignableFrom(backendType),
                $"{backendType.Name} must implement IBiasActivationBackend.");
            Assert.True(typeof(INativeGpuCodegenExecutor).IsAssignableFrom(backendType),
                $"{backendType.Name} must implement INativeGpuCodegenExecutor.");
            Assert.True(typeof(IKnowledgeDistillationBackend).IsAssignableFrom(backendType),
                $"{backendType.Name} must implement IKnowledgeDistillationBackend.");
        }
    }

    [Fact]
    public void AllSixSourceEmitters_EmitSwiGluTrailingBiasGeluAndExtendedElementwiseGraphs()
    {
        // 1. Trailing-1D BroadcastAdd + GELU: [4, 8] + [8] -> [4, 8]
        var biasGeluGraph = new CodegenGraph();
        int mainIn = biasGeluGraph.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 4, 8 }, 0));
        int biasIn = biasGeluGraph.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 8 }, 1));
        int sumNode = biasGeluGraph.AddNode(new CodegenNode(CodegenOpKind.Add, new[] { mainIn, biasIn }, CodegenElementType.Float32, new[] { 4, 8 }));
        int geluNode = biasGeluGraph.AddNode(new CodegenNode(CodegenOpKind.GELU, new[] { sumNode }, CodegenElementType.Float32, new[] { 4, 8 }));
        biasGeluGraph.AddNode(new CodegenNode(CodegenOpKind.StoreOutput, new[] { geluNode }, CodegenElementType.Float32, new[] { 4, 8 }, 0));

        // 2. SwiGLU + SoftPlus + HardSwish + ELU + Constant scale chain: [16]. ELU is the chain's conditional (SoftPlus
        // is branch-free), so WGSL still has to lower a select.
        var chainGraph = new CodegenGraph();
        int gateIn = chainGraph.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 16 }, 0));
        int upIn = chainGraph.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 16 }, 1));
        int swish = chainGraph.AddNode(new CodegenNode(CodegenOpKind.Swish, new[] { gateIn }, CodegenElementType.Float32, new[] { 16 }));
        int prod = chainGraph.AddNode(new CodegenNode(CodegenOpKind.Mul, new[] { swish, upIn }, CodegenElementType.Float32, new[] { 16 }));
        int cScale = chainGraph.AddNode(new CodegenNode(CodegenOpKind.Constant, Array.Empty<int>(), CodegenElementType.Float32, new[] { 16 }, 0.5f));
        int scaled = chainGraph.AddNode(new CodegenNode(CodegenOpKind.Mul, new[] { prod, cScale }, CodegenElementType.Float32, new[] { 16 }));
        int sp = chainGraph.AddNode(new CodegenNode(CodegenOpKind.SoftPlus, new[] { scaled }, CodegenElementType.Float32, new[] { 16 }));
        int hsw = chainGraph.AddNode(new CodegenNode(CodegenOpKind.HardSwish, new[] { sp }, CodegenElementType.Float32, new[] { 16 }));
        int elu = chainGraph.AddNode(new CodegenNode(CodegenOpKind.ELU, new[] { hsw }, CodegenElementType.Float32, new[] { 16 }));
        chainGraph.AddNode(new CodegenNode(CodegenOpKind.StoreOutput, new[] { elu }, CodegenElementType.Float32, new[] { 16 }, 0));

        IKernelEmitter[] emitters =
        {
            new NvrtcGraphEmitter(),
            new HipEmitter(),
            new OpenClEmitter(),
            new GlslEmitter(),
            new MslEmitter(),
            new WgslEmitter(),
        };

        foreach (var emitter in emitters)
        {
            var r1 = emitter.Emit(biasGeluGraph, CodegenElementType.Float32);
            Assert.False(r1.Declined, $"{emitter.GetType().Name} declined trailing-1D Bias+GELU: {r1.DeclineReason}");
            Assert.NotNull(r1.Kernel);
            var s1 = Assert.IsType<string>(r1.Source);
            Assert.False(string.IsNullOrWhiteSpace(s1));
            if (r1.Kernel is GpuSourceKernel gsk)
            {
                Assert.Equal(32, gsk.GetRequiredInputElements(0, 32));
                Assert.Equal(8, gsk.GetRequiredInputElements(1, 32));
            }

            var r2 = emitter.Emit(chainGraph, CodegenElementType.Float32);
            Assert.False(r2.Declined, $"{emitter.GetType().Name} declined SwiGLU+SoftPlus+HardSwish+ELU chain: {r2.DeclineReason}");
            Assert.NotNull(r2.Kernel);
            if (emitter is WgslEmitter)
            {
                var s2 = Assert.IsType<string>(r2.Source);
                Assert.DoesNotContain("?", s2);
                Assert.Contains("select(", s2);
            }
        }
    }

    [Fact]
    public void HipAndOpenClPoolCapacityRounding_RespectsSizeClasses()
    {
        Assert.Equal(768, GpuBufferPool<CudaBackend.CudaGpuBuffer>.ComputeSizeClassCeiling(600));
        Assert.Equal(1024, GpuBufferPool<CudaBackend.CudaGpuBuffer>.ComputeSizeClassCeiling(800));
    }

    [Fact]
    public void LiveAvailableBackends_ExecuteFusedRowMaskAndBiasActivationKernels_MatchingCpu()
    {
        var candidates = new List<Func<(IDirectGpuBackend? Backend, bool DisposeAfter)>>
        {
            static () =>
            {
                try
                {
                    var b = new CudaBackend();
                    if (b.IsAvailable)
                        return (b, true);
                    b.Dispose();
                    return (null, false);
                }
                catch { return (null, false); }
            },
            static () =>
            {
                try
                {
                    var b = new OpenClBackend();
                    if (b.IsAvailable)
                        return (b, true);
                    b.Dispose();
                    return (null, false);
                }
                catch { return (null, false); }
            },
            static () =>
            {
                try
                {
                    var vk = VulkanBackend.Instance;
                    vk.Initialize();
                    return vk.IsAvailable && vk.IsGlslCompilerAvailable
                        ? (vk, false)
                        : (null, false);
                }
                catch { return (null, false); }
            },
        };

        const int rows = 4;
        const int cols = 32;
        var x = new float[rows * cols];
        var res = new float[rows * cols];
        var gamma = new float[cols];
        var beta = new float[cols];
        var bias = new float[cols];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = ((i * 17 % 29) - 14) * 0.1f;
            res[i] = ((i * 11 % 23) - 11) * 0.07f;
        }
        for (int c = 0; c < cols; c++)
        {
            gamma[c] = 0.8f + (c % 5) * 0.1f;
            beta[c] = (c % 7 - 3) * 0.05f;
            bias[c] = (c % 9 - 4) * 0.12f;
        }

        var expectedRmsOut = new float[rows * cols];
        var expectedRms = new float[rows];
        CompiledFusedKernels.RmsNormResidualForward(x, res, gamma, expectedRmsOut, Span<float>.Empty, expectedRms, rows, cols, 1e-5f);

        var expectedLnOut = new float[rows * cols];
        var expectedMean = new float[rows];
        var expectedInvStd = new float[rows];
        CompiledFusedKernels.LayerNormResidualForward(x, res, gamma, beta, expectedLnOut, expectedMean, expectedInvStd, rows, cols, 1e-5f);

        var expectedBiasGelu = new float[rows * cols];
        CompiledFusedKernels.BiasActivationRowForward(x, bias, expectedBiasGelu, rows, cols, CompiledFusedKernels.RowActivationKind.GELU);

        foreach (var factory in candidates)
        {
            var (backend, disposeAfter) = factory();
            if (backend is null || !backend.IsAvailable)
                continue;

            try
            {
                var rowBackend = Assert.IsAssignableFrom<IFusedRowKernelBackend>(backend);
                var biasBackend = Assert.IsAssignableFrom<IBiasActivationBackend>(backend);
                var maskBackend = Assert.IsAssignableFrom<IDevicePredicatedMaskBackend>(backend);

                using var bufX = backend.AllocateBuffer(x);
                using var bufRes = backend.AllocateBuffer(res);
                using var bufGamma = backend.AllocateBuffer(gamma);
                using var bufBeta = backend.AllocateBuffer(beta);
                using var bufBias = backend.AllocateBuffer(bias);
                using var bufOut = backend.AllocateBuffer(rows * cols);
                using var bufStat1 = backend.AllocateBuffer(rows);
                using var bufStat2 = backend.AllocateBuffer(rows);

                Assert.True(rowBackend.TryFusedRmsNormResidual(bufX, bufRes, bufGamma, bufOut, bufStat1, rows, cols, 1e-5f),
                    $"{backend.BackendName} TryFusedRmsNormResidual returned false.");
                backend.Synchronize();
                var actualRmsOut = backend.DownloadBuffer(bufOut);
                for (int i = 0; i < expectedRmsOut.Length; i++)
                    Assert.True(Math.Abs(expectedRmsOut[i] - actualRmsOut[i]) <= 2e-4f,
                        $"{backend.BackendName} RmsNormResidual mismatch at {i}: expected {expectedRmsOut[i]}, got {actualRmsOut[i]}");

                Assert.True(rowBackend.TryFusedLayerNormResidual(bufX, bufRes, bufGamma, bufBeta, bufOut, bufStat1, bufStat2, rows, cols, 1e-5f),
                    $"{backend.BackendName} TryFusedLayerNormResidual returned false.");
                backend.Synchronize();
                var actualLnOut = backend.DownloadBuffer(bufOut);
                for (int i = 0; i < expectedLnOut.Length; i++)
                    Assert.True(Math.Abs(expectedLnOut[i] - actualLnOut[i]) <= 2e-4f,
                        $"{backend.BackendName} LayerNormResidual mismatch at {i}: expected {expectedLnOut[i]}, got {actualLnOut[i]}");

                Assert.True(biasBackend.TryBiasAddActivation(bufX, bufBias, bufOut, rows, cols, FusedActivationType.GELU),
                    $"{backend.BackendName} TryBiasAddActivation(GELU) returned false.");
                backend.Synchronize();
                var actualBiasGelu = backend.DownloadBuffer(bufOut);
                for (int i = 0; i < expectedBiasGelu.Length; i++)
                    Assert.True(Math.Abs(expectedBiasGelu[i] - actualBiasGelu[i]) <= 5e-4f,
                        $"{backend.BackendName} BiasAddActivation(GELU) mismatch at {i}: expected {expectedBiasGelu[i]}, got {actualBiasGelu[i]}");

                var scores = new float[] { float.NaN, 2.0f, 1.0f, 5.0f, -1.0f, 5.0f };
                using var bufScores = backend.AllocateBuffer(scores);
                using var bufTopK = backend.AllocateBuffer(scores.Length);
                Assert.True(maskBackend.TryComputePredicatedTopKMask(bufScores, bufTopK, rows: 2, cols: 3, k: 2),
                    $"{backend.BackendName} TryComputePredicatedTopKMask returned false.");
                backend.Synchronize();
                var actualTopK = backend.DownloadBuffer(bufTopK);
                Assert.Equal(new float[] { 0f, 1f, 1f, 1f, 0f, 1f }, actualTopK);
            }
            finally
            {
                if (disposeAfter)
                    backend.Dispose();
            }
        }
    }
}
