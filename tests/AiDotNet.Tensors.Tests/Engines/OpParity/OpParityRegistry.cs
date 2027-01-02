// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CPU-vs-GPU op-parity scaffold (Tensors #775). OpInfo registry.
// Phase 1 seeds the ViT-path ops implicated by #775 (patch-embed conv, matmul, softmax,
// LayerNorm, GELU/Sigmoid) to localize the CPU/GPU divergence; expands to the full IEngine
// surface from here. Tolerances: exact ops at 0 ULP; accumulation ops at a fp32 relative bound
// (matched to the 1e-3 the existing GPU parity tests use); elementwise transcendentals at a few ULP.
#if NETCOREAPP

using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Tests.Engines.OpParity;

public static partial class OpParityRegistry
{
    /// <summary>Every registered parity case (the ViT-path localization set + the broad
    /// elementwise/reduction batch). Tests and the coverage audit run over this.</summary>
    public static IEnumerable<OpCase> All() => ViTPath().Concat(Elementwise()).Concat(Elementwise2())
        .Concat(BinaryScalarShape()).Concat(ReduceNormPool()).Concat(BackwardMatmul())
        .Concat(ConvIndexLoss()).Concat(MoreMathShape()).Concat(GatedMisc()).Concat(PadDistDiag())
        .Concat(IndexComplexAudio()).Concat(NativeAudioBox()).Concat(ScatterSoftmaxMisc()).Concat(ConvPoolLinear())
        .Concat(SpecialAttnNorm()).Concat(SlicePoolTake()).Concat(GridConvBwdLoss()).Concat(SliceScatterMisc())
        .Concat(NormConvBackward()).Concat(StackIndexEmbed()).Concat(FusedLinAffine()).Concat(GluCropSoftmaxBwd())
        .Concat(MoreBackward()).Concat(AudioFftSplat()).Concat(GeometryNerf()).Concat(FusedRoiLoss())
        .Concat(Conv3DBoxIou()).Concat(SortConvInterp()).Concat(AttentionFused())
        .Concat(ScalarShapePad())
        .Concat(WithGraphExpectation(ComplexReal(), GraphCaptureExpectation.MixedElementTypes))
        .Concat(TensorMathBatch())
        .Concat(FusedConvMlp()).Concat(GatherScatterPool()).Concat(SdpaScatterUnique())
        .Concat(RecurrentScans()).Concat(MoreScansComplex()).Concat(AudioSpectral())
        .Concat(ReduceBackwardMisc()).Concat(DeformMesh()).Concat(DeformGridScatterBwd())
        .Concat(LocalConvPool3D()).Concat(PsRoiOctonionReduceBwd()).Concat(ComplexIfftSpiral())
        .Concat(SpiralBwdPosEnc()).Concat(GroupedDeformBwdMisc()).Concat(MaskedGraphFusedBwd())
        .Concat(AttentionGraphBwd()).Concat(FlashBwdFusedTrilinear()).Concat(TrilinearBwdMhgaGrid())
        .Concat(BceScatterMaskBwd()).Concat(MaxoutSpectral()).Concat(NerfSplatSh())
        .Concat(ShBwdCtcSpectralBatch()).Concat(MaxPoolBwdAudio()).Concat(FoldReorderUnique())
        .Concat(ConjReorderNdIfft()).Concat(MaskedSelectScatter()).Concat(IrfftBatch())
        .Concat(InPlaceAndIndexParityGaps())
        .Concat(ResidentLayoutEmbeddingHashBackward()).Concat(DeterministicPendingAudio())
        .Concat(WithGraphExpectation(NativeComplexPending(), GraphCaptureExpectation.MixedElementTypes))
        .Concat(WithGraphExpectation(TensorPredicatePending(), GraphCaptureExpectation.MixedElementTypes))
        .Concat(WithGraphExpectation(IntegerIndexPending(), GraphCaptureExpectation.MixedElementTypes))
        .Concat(WithGraphExpectation(DeterministicDiscretePending(), GraphCaptureExpectation.MixedElementTypes))
        .Concat(RandomAndHostContractPending()).Concat(OutputContractCases()).Concat(TorchModelOps())
        .Concat(CoverageBatchA()).Concat(CoverageBatchB()).Concat(CoverageBatchC()).Concat(CoverageBatchD());

    private static IEnumerable<OpCase> WithGraphExpectation(
        IEnumerable<OpCase> cases,
        GraphCaptureExpectation expectation)
    {
        foreach (OpCase op in cases)
        {
            op.GraphCaptureExpectation = expectation;
            yield return op;
        }
    }

    private static OpCase HomogeneousOutputCase(
        string name,
        string category,
        string opMethod,
        Func<IEngine, Tensor<float>[]> runFloat,
        Func<IEngine, Tensor<double>[]> runDouble,
        ParityTol tolerance,
        GraphCaptureExpectation graphCaptureExpectation = GraphCaptureExpectation.Required,
        TensorOutputComparison[]? outputComparisons = null,
        GraphOutputDependency[]? graphOutputDependencies = null,
        TensorOutputOverload outputOverload = TensorOutputOverload.Unspecified,
        GraphCaptureSignatureConstraint graphCaptureSignatureConstraint = GraphCaptureSignatureConstraint.None,
        GraphCaptureSignatureOverload graphCaptureSignatureOverload = GraphCaptureSignatureOverload.Unspecified,
        GpuReadbackContract gpuReadbackContract = GpuReadbackContract.None)
    {
        var op = new OpCase(
            name,
            category,
            engine => ProjectMany(engine, runFloat(engine)),
            engine => ProjectMany(engine, runDouble(engine)),
            tolerance,
            opMethod: opMethod,
            gpuMinimumKernelLaunches: 2)
        {
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = runFloat,
            RunDoubleOutputs = runDouble,
            GraphCaptureExpectation = graphCaptureExpectation,
            GraphCaptureSignatureOverload = graphCaptureSignatureOverload,
            TensorOutputComparisons = outputComparisons,
            GraphOutputDependencies = graphOutputDependencies,
            TensorOutputOverload = outputOverload,
            GpuReadbackContract = gpuReadbackContract
        };
        if (graphCaptureSignatureConstraint != GraphCaptureSignatureConstraint.None)
            op.GraphCaptureSignatureConstraint = graphCaptureSignatureConstraint;
        return op;
    }

    private static OpCase HeterogeneousOutputCase(
        string name,
        string category,
        string opMethod,
        Func<IEngine, HeterogeneousTensorOutputs<float>> runFloat,
        Func<IEngine, HeterogeneousTensorOutputs<double>> runDouble,
        ParityTol tolerance,
        GraphCaptureExpectation graphCaptureExpectation = GraphCaptureExpectation.HeterogeneousOutput,
        GraphCaptureSignatureConstraint graphCaptureSignatureConstraint = GraphCaptureSignatureConstraint.None,
        GpuReadbackContract gpuReadbackContract = GpuReadbackContract.None,
        bool graphCaptureRecordsMixedSignature = false)
    {
        var op = new OpCase(
            name,
            category,
            engine => runFloat(engine).Numeric[0],
            engine => runDouble(engine).Numeric[0],
            tolerance,
            opMethod: opMethod)
        {
            TensorOutputContract = TensorOutputContract.HeterogeneousMultiple,
            RunFloatHeterogeneousOutputs = runFloat,
            RunDoubleHeterogeneousOutputs = runDouble,
            GraphCaptureExpectation = graphCaptureExpectation,
            GpuReadbackContract = gpuReadbackContract,
            GraphCaptureRecordsMixedSignature = graphCaptureRecordsMixedSignature
        };
        if (graphCaptureSignatureConstraint != GraphCaptureSignatureConstraint.None)
            op.GraphCaptureSignatureConstraint = graphCaptureSignatureConstraint;
        return op;
    }

    public static IEnumerable<OpCase> OutputContractCases() =>
        OutputContractShapeCases()
            .Concat(OutputContractNormalizationCases())
            .Concat(OutputContractBackwardCases())
            .Concat(OutputContractSignalCases())
            .Concat(OutputContractGeometryCases())
            .Concat(OutputContractIndexCases()).Concat(TorchParityContractCases());

    private static IEnumerable<OpCase> OutputContractShapeCases()
    {
        var split = OpInput.Rand(7000, new[] { 4, 6 });
        yield return HomogeneousOutputCase("TensorSplit[all-outputs]", "shape", "TensorSplit",
            e => e.TensorSplit(split.F(), 3, 1),
            e => e.TensorSplit(split.D(), 3, 1), ParityTol.Exact);
        yield return HomogeneousOutputCase("TensorHSplit[all-outputs]", "shape", "TensorHSplit",
            e => e.TensorHSplit(split.F(), 3),
            e => e.TensorHSplit(split.D(), 3), ParityTol.Exact);

        var uneven = OpInput.Rand(7001, new[] { 4, 7 });
        yield return HomogeneousOutputCase("TensorTensorSplit[all-outputs]", "shape", "TensorTensorSplit",
            e => e.TensorTensorSplit(uneven.F(), 3, 1),
            e => e.TensorTensorSplit(uneven.D(), 3, 1), ParityTol.Exact,
            outputOverload: TensorOutputOverload.TensorTensorSplit_Tensor_T_Int32_Int32);
        yield return HomogeneousOutputCase("TensorTensorSplit[indices;all-outputs]", "shape", "TensorTensorSplit",
            e => e.TensorTensorSplit(uneven.F(), new[] { 2, 5 }, 1),
            e => e.TensorTensorSplit(uneven.D(), new[] { 2, 5 }, 1), ParityTol.Exact,
            outputOverload: TensorOutputOverload.TensorTensorSplit_Tensor_T_Int32Array_Int32);

        var vertical = OpInput.Rand(7002, new[] { 6, 4 });
        yield return HomogeneousOutputCase("TensorVSplit[all-outputs]", "shape", "TensorVSplit",
            e => e.TensorVSplit(vertical.F(), 3),
            e => e.TensorVSplit(vertical.D(), 3), ParityTol.Exact);

        var depth = OpInput.Rand(7003, new[] { 2, 3, 6 });
        yield return HomogeneousOutputCase("TensorDSplit[all-outputs]", "shape", "TensorDSplit",
            e => e.TensorDSplit(depth.F(), 3),
            e => e.TensorDSplit(depth.D(), 3), ParityTol.Exact);

        var unstack = OpInput.Rand(7004, new[] { 2, 3, 4 });
        yield return HomogeneousOutputCase("TensorUnstack[all-outputs]", "shape", "TensorUnstack",
            e => e.TensorUnstack(unstack.F(), 1),
            e => e.TensorUnstack(unstack.D(), 1), ParityTol.Exact);

        var broadcastA = OpInput.Rand(7005, new[] { 2, 1, 3 });
        var broadcastB = OpInput.Rand(7006, new[] { 1, 4, 1 });
        yield return HomogeneousOutputCase("TensorBroadcastTensors[all-outputs]", "shape", "TensorBroadcastTensors",
            e => e.TensorBroadcastTensors(new[] { broadcastA.F(), broadcastB.F() }),
            e => e.TensorBroadcastTensors(new[] { broadcastA.D(), broadcastB.D() }), ParityTol.Exact);

        var gridX = OpInput.From(new[] { -1.0, 0.0, 2.0 }, new[] { 3 });
        var gridY = OpInput.From(new[] { 10.0, 20.0, 30.0, 40.0 }, new[] { 4 });
        yield return HomogeneousOutputCase("TensorMeshgrid[all-outputs]", "shape", "TensorMeshgrid",
            e => e.TensorMeshgrid(new[] { gridX.F(), gridY.F() }, "xy"),
            e => e.TensorMeshgrid(new[] { gridX.D(), gridY.D() }, "xy"), ParityTol.Exact,
            outputOverload: TensorOutputOverload.TensorMeshgrid_Tensor_TArray_String);
        yield return HomogeneousOutputCase("TensorMeshgrid[two-input;all-outputs]", "shape", "TensorMeshgrid",
            e =>
            {
                var result = e.TensorMeshgrid(gridX.F(), gridY.F());
                return new[] { result.X, result.Y };
            },
            e =>
            {
                var result = e.TensorMeshgrid(gridX.D(), gridY.D());
                return new[] { result.X, result.Y };
            }, ParityTol.Exact,
            outputOverload: TensorOutputOverload.TensorMeshgrid_Tensor_T_Tensor_T);

        var complexAReal = OpInput.Rand(7010, new[] { 2, 3 });
        var complexAImag = OpInput.Rand(7011, new[] { 2, 3 });
        var complexBReal = OpInput.Rand(7012, new[] { 3, 4 });
        var complexBImag = OpInput.Rand(7013, new[] { 3, 4 });
        yield return HomogeneousOutputCase("ComplexMatMul[all-outputs]", "complex", "ComplexMatMul",
            e =>
            {
                var result = e.ComplexMatMul(complexAReal.F(), complexAImag.F(), complexBReal.F(), complexBImag.F());
                return new[] { result.real, result.imag };
            },
            e =>
            {
                var result = e.ComplexMatMul(complexAReal.D(), complexAImag.D(), complexBReal.D(), complexBImag.D());
                return new[] { result.real, result.imag };
            }, ParityTol.Accum(2e-3));

        var complexReal = OpInput.Rand(7014, new[] { 3, 5 });
        var complexImag = OpInput.Rand(7015, new[] { 3, 5 });
        yield return HomogeneousOutputCase("ComplexNormalize[all-outputs]", "complex", "ComplexNormalize",
            e =>
            {
                var result = e.ComplexNormalize(complexReal.F(), complexImag.F());
                return new[] { result.real, result.imag };
            },
            e =>
            {
                var result = e.ComplexNormalize(complexReal.D(), complexImag.D());
                return new[] { result.real, result.imag };
            }, ParityTol.Accum(2e-3));
    }

    private static IEnumerable<OpCase> OutputContractNormalizationCases()
    {
        var matrix = OpInput.Rand(7040, new[] { 4, 16 });
        var matrixGamma = OpInput.Rand(7041, new[] { 16 }, 0.5, 1.5);
        var matrixBeta = OpInput.Rand(7042, new[] { 16 }, -0.2, 0.2);

        yield return HomogeneousOutputCase("LayerNorm[all-outputs]", "norm", "LayerNorm",
            e =>
            {
                var result = e.LayerNorm(matrix.F(), matrixGamma.F(), matrixBeta.F(), 1e-5, out var mean, out var variance);
                return new[] { result, mean, variance };
            },
            e =>
            {
                var result = e.LayerNorm(matrix.D(), matrixGamma.D(), matrixBeta.D(), 1e-5, out var mean, out var variance);
                return new[] { result, mean, variance };
            }, ParityTol.Accum(1e-3));

        yield return HomogeneousOutputCase("RMSNorm[all-outputs]", "norm", "RMSNorm",
            e =>
            {
                var result = e.RMSNorm(matrix.F(), matrixGamma.F(), 1e-5, out var rms);
                return new[] { result, rms };
            },
            e =>
            {
                var result = e.RMSNorm(matrix.D(), matrixGamma.D(), 1e-5, out var rms);
                return new[] { result, rms };
            }, ParityTol.Accum(1e-3));

        var image = OpInput.Rand(7050, new[] { 2, 4, 3, 3 });
        var imageGamma = OpInput.Rand(7051, new[] { 4 }, 0.5, 1.5);
        var imageBeta = OpInput.Rand(7052, new[] { 4 }, -0.2, 0.2);
        yield return HomogeneousOutputCase("BatchNorm[all-outputs]", "norm", "BatchNorm",
            e =>
            {
                var result = e.BatchNorm(image.F(), imageGamma.F(), imageBeta.F(), 1e-5, out var mean, out var variance);
                return new[] { result, mean, variance };
            },
            e =>
            {
                var result = e.BatchNorm(image.D(), imageGamma.D(), imageBeta.D(), 1e-5, out var mean, out var variance);
                return new[] { result, mean, variance };
            }, ParityTol.Accum(1e-3));

        yield return HomogeneousOutputCase("GroupNorm[all-outputs]", "norm", "GroupNorm",
            e =>
            {
                var result = e.GroupNorm(image.F(), 2, imageGamma.F(), imageBeta.F(), 1e-5, out var mean, out var variance);
                return new[] { result, mean, variance };
            },
            e =>
            {
                var result = e.GroupNorm(image.D(), 2, imageGamma.D(), imageBeta.D(), 1e-5, out var mean, out var variance);
                return new[] { result, mean, variance };
            }, ParityTol.Accum(1e-3));

        yield return HomogeneousOutputCase("GroupNormInto[all-outputs]", "norm", "GroupNormInto",
            e =>
            {
                var output = new Tensor<float>(new float[image.Shape.Aggregate(1, (a, b) => a * b)], image.Shape);
                e.GroupNormInto(output, image.F(), 2, imageGamma.F(), imageBeta.F(), 1e-5, out var mean, out var variance);
                return new[] { output, mean, variance };
            },
            e =>
            {
                var output = new Tensor<double>(new double[image.Shape.Aggregate(1, (a, b) => a * b)], image.Shape);
                e.GroupNormInto(output, image.D(), 2, imageGamma.D(), imageBeta.D(), 1e-5, out var mean, out var variance);
                return new[] { output, mean, variance };
            }, ParityTol.Accum(1e-3));

        yield return HomogeneousOutputCase("InstanceNorm[all-outputs]", "norm", "InstanceNorm",
            e =>
            {
                var result = e.InstanceNorm(image.F(), imageGamma.F(), imageBeta.F(), 1e-5, out var mean, out var variance);
                return new[] { result, mean, variance };
            },
            e =>
            {
                var result = e.InstanceNorm(image.D(), imageGamma.D(), imageBeta.D(), 1e-5, out var mean, out var variance);
                return new[] { result, mean, variance };
            }, ParityTol.Accum(1e-3));

        var runningMean = OpInput.Rand(7053, new[] { 4 }, -0.2, 0.2);
        var runningVariance = OpInput.RandPositive(7054, new[] { 4 }, 0.5, 1.5);
        yield return HomogeneousOutputCase("FusedBatchNorm[all-outputs]", "norm", "FusedBatchNorm",
            e =>
            {
                var result = e.FusedBatchNorm(image.F(), imageGamma.F(), imageBeta.F(), runningMean.F(), runningVariance.F(),
                    1e-5, 0.1, false, FusedActivationType.None, out var saveMean, out var saveVariance);
                return new[] { result, saveMean, saveVariance };
            },
            e =>
            {
                var result = e.FusedBatchNorm(image.D(), imageGamma.D(), imageBeta.D(), runningMean.D(), runningVariance.D(),
                    1e-5, 0.1, false, FusedActivationType.None, out var saveMean, out var saveVariance);
                return new[] { result, saveMean, saveVariance };
            }, ParityTol.Accum(1e-3));

        yield return HomogeneousOutputCase("Dropout[all-outputs;eval]", "random", "Dropout",
            e =>
            {
                var result = e.Dropout(matrix.F(), 0.25, false, out var mask);
                return new[] { result, mask };
            },
            e =>
            {
                var result = e.Dropout(matrix.D(), 0.25, false, out var mask);
                return new[] { result, mask };
            }, ParityTol.Exact,
            graphOutputDependencies: new[]
            {
                GraphOutputDependency.MutableInput,
                GraphOutputDependency.InputIndependent
            });
    }

    private static IEnumerable<OpCase> OutputContractBackwardCases()
    {
        var matrix = OpInput.Rand(7070, new[] { 4, 16 });
        var matrixGamma = OpInput.Rand(7071, new[] { 16 }, 0.5, 1.5);
        var matrixBeta = OpInput.Rand(7072, new[] { 16 }, -0.2, 0.2);
        var matrixGradient = OpInput.Rand(7073, new[] { 4, 16 });

        yield return HomogeneousOutputCase("LayerNormBackward[all-outputs]", "norm-bwd", "LayerNormBackward",
            e =>
            {
                e.LayerNorm(matrix.F(), matrixGamma.F(), matrixBeta.F(), 1e-5, out var mean, out var variance);
                var inputGradient = e.LayerNormBackward(matrixGradient.F(), matrix.F(), matrixGamma.F(), mean, variance,
                    1e-5, out var gammaGradient, out var betaGradient);
                return new[] { inputGradient, gammaGradient, betaGradient };
            },
            e =>
            {
                e.LayerNorm(matrix.D(), matrixGamma.D(), matrixBeta.D(), 1e-5, out var mean, out var variance);
                var inputGradient = e.LayerNormBackward(matrixGradient.D(), matrix.D(), matrixGamma.D(), mean, variance,
                    1e-5, out var gammaGradient, out var betaGradient);
                return new[] { inputGradient, gammaGradient, betaGradient };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);

        yield return HomogeneousOutputCase("RMSNormBackward[all-outputs]", "norm-bwd", "RMSNormBackward",
            e =>
            {
                e.RMSNorm(matrix.F(), matrixGamma.F(), 1e-5, out var rms);
                var inputGradient = e.RMSNormBackward(matrixGradient.F(), matrix.F(), matrixGamma.F(), rms,
                    1e-5, out var gammaGradient);
                return new[] { inputGradient, gammaGradient };
            },
            e =>
            {
                e.RMSNorm(matrix.D(), matrixGamma.D(), 1e-5, out var rms);
                var inputGradient = e.RMSNormBackward(matrixGradient.D(), matrix.D(), matrixGamma.D(), rms,
                    1e-5, out var gammaGradient);
                return new[] { inputGradient, gammaGradient };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);

        var image = OpInput.Rand(7080, new[] { 2, 4, 3, 3 });
        var imageGamma = OpInput.Rand(7081, new[] { 4 }, 0.5, 1.5);
        var imageBeta = OpInput.Rand(7082, new[] { 4 }, -0.2, 0.2);
        var imageGradient = OpInput.Rand(7083, new[] { 2, 4, 3, 3 });

        yield return HomogeneousOutputCase("BatchNormBackward[all-outputs]", "norm-bwd", "BatchNormBackward",
            e =>
            {
                e.BatchNorm(image.F(), imageGamma.F(), imageBeta.F(), 1e-5, out var mean, out var variance);
                var inputGradient = e.BatchNormBackward(imageGradient.F(), image.F(), imageGamma.F(), mean, variance,
                    1e-5, out var gammaGradient, out var betaGradient);
                return new[] { inputGradient, gammaGradient, betaGradient };
            },
            e =>
            {
                e.BatchNorm(image.D(), imageGamma.D(), imageBeta.D(), 1e-5, out var mean, out var variance);
                var inputGradient = e.BatchNormBackward(imageGradient.D(), image.D(), imageGamma.D(), mean, variance,
                    1e-5, out var gammaGradient, out var betaGradient);
                return new[] { inputGradient, gammaGradient, betaGradient };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);

        yield return HomogeneousOutputCase("GroupNormBackward[all-outputs]", "norm-bwd", "GroupNormBackward",
            e =>
            {
                e.GroupNorm(image.F(), 2, imageGamma.F(), imageBeta.F(), 1e-5, out var mean, out var variance);
                var inputGradient = e.GroupNormBackward(imageGradient.F(), image.F(), 2, imageGamma.F(), mean, variance,
                    1e-5, out var gammaGradient, out var betaGradient);
                return new[] { inputGradient, gammaGradient, betaGradient };
            },
            e =>
            {
                e.GroupNorm(image.D(), 2, imageGamma.D(), imageBeta.D(), 1e-5, out var mean, out var variance);
                var inputGradient = e.GroupNormBackward(imageGradient.D(), image.D(), 2, imageGamma.D(), mean, variance,
                    1e-5, out var gammaGradient, out var betaGradient);
                return new[] { inputGradient, gammaGradient, betaGradient };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);

        yield return HomogeneousOutputCase("InstanceNormBackward[all-outputs]", "norm-bwd", "InstanceNormBackward",
            e =>
            {
                e.InstanceNorm(image.F(), imageGamma.F(), imageBeta.F(), 1e-5, out var mean, out var variance);
                var inputGradient = e.InstanceNormBackward(imageGradient.F(), image.F(), imageGamma.F(), mean, variance,
                    1e-5, out var gammaGradient, out var betaGradient);
                return new[] { inputGradient, gammaGradient, betaGradient };
            },
            e =>
            {
                e.InstanceNorm(image.D(), imageGamma.D(), imageBeta.D(), 1e-5, out var mean, out var variance);
                var inputGradient = e.InstanceNormBackward(imageGradient.D(), image.D(), imageGamma.D(), mean, variance,
                    1e-5, out var gammaGradient, out var betaGradient);
                return new[] { inputGradient, gammaGradient, betaGradient };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);

        var linearInput = OpInput.Rand(7090, new[] { 4, 8 });
        var linearWeights = OpInput.Rand(7091, new[] { 8, 6 });
        var linearPreActivation = OpInput.Rand(7092, new[] { 4, 6 });
        var linearGradient = OpInput.Rand(7093, new[] { 4, 6 });
        yield return HomogeneousOutputCase("FusedLinearBackward[all-outputs]", "matmul-bwd", "FusedLinearBackward",
            e =>
            {
                var inputGradient = e.FusedLinearBackward(linearGradient.F(), linearInput.F(), linearWeights.F(),
                    linearPreActivation.F(), FusedActivationType.None, out var weightGradient, out var biasGradient);
                return new[] { inputGradient, weightGradient, biasGradient! };
            },
            e =>
            {
                var inputGradient = e.FusedLinearBackward(linearGradient.D(), linearInput.D(), linearWeights.D(),
                    linearPreActivation.D(), FusedActivationType.None, out var weightGradient, out var biasGradient);
                return new[] { inputGradient, weightGradient, biasGradient! };
            }, ParityTol.Accum(1e-3), GraphCaptureExpectation.BackwardKernel);

        var preluInput = OpInput.Rand(7100, new[] { 3, 4 }, -2.0, 2.0);
        var preluAlpha = OpInput.RandPositive(7101, new[] { 4 }, 0.1, 0.4);
        var preluGradient = OpInput.Rand(7102, new[] { 3, 4 });
        yield return HomogeneousOutputCase("PReLUBackward[all-outputs]", "activation-bwd", "PReLUBackward",
            e =>
            {
                var result = e.PReLUBackward(preluGradient.F(), preluInput.F(), preluAlpha.F());
                return new[] { result.inputGrad, result.alphaGrad };
            },
            e =>
            {
                var result = e.PReLUBackward(preluGradient.D(), preluInput.D(), preluAlpha.D());
                return new[] { result.inputGrad, result.alphaGrad };
            }, ParityTol.Accum(1e-3), GraphCaptureExpectation.BackwardKernel);

        var rbfInput = OpInput.Rand(7110, new[] { 4, 5 });
        var rbfCenters = OpInput.Rand(7111, new[] { 3, 5 });
        var rbfEpsilons = OpInput.RandPositive(7112, new[] { 3 }, 0.5, 1.5);
        var rbfGradient = OpInput.Rand(7113, new[] { 4, 3 });
        yield return HomogeneousOutputCase("RBFKernelBackward[all-outputs]", "kernel-bwd", "RBFKernelBackward",
            e =>
            {
                var input = rbfInput.F(); var centers = rbfCenters.F(); var epsilons = rbfEpsilons.F();
                var output = e.RBFKernel(input, centers, epsilons);
                var result = e.RBFKernelBackward(rbfGradient.F(), input, centers, epsilons, output);
                return new[] { result.gradInput, result.gradCenters, result.gradEpsilons };
            },
            e =>
            {
                var input = rbfInput.D(); var centers = rbfCenters.D(); var epsilons = rbfEpsilons.D();
                var output = e.RBFKernel(input, centers, epsilons);
                var result = e.RBFKernelBackward(rbfGradient.D(), input, centers, epsilons, output);
                return new[] { result.gradInput, result.gradCenters, result.gradEpsilons };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);

        var boxesA = OpInput.From(new double[] { 0, 0, 2, 2, 1, 1, 3, 4, 0, 1, 4, 3 }, new[] { 3, 4 });
        var boxesB = OpInput.From(new double[] { 0, 0, 2, 3, 1, 0, 3, 3 }, new[] { 2, 4 });
        var boxGradient = OpInput.Rand(7120, new[] { 3, 2 });

        Tensor<float>[] BoxFloat(IEngine e, Func<IEngine, Tensor<float>, Tensor<float>, Tensor<float>, (Tensor<float>, Tensor<float>)> run)
        {
            var result = run(e, boxGradient.F(), boxesA.F(), boxesB.F());
            return new[] { result.Item1, result.Item2 };
        }
        Tensor<double>[] BoxDouble(IEngine e, Func<IEngine, Tensor<double>, Tensor<double>, Tensor<double>, (Tensor<double>, Tensor<double>)> run)
        {
            var result = run(e, boxGradient.D(), boxesA.D(), boxesB.D());
            return new[] { result.Item1, result.Item2 };
        }

        yield return HomogeneousOutputCase("BoxIouBackward[all-outputs]", "box-bwd", "BoxIouBackward",
            e => BoxFloat(e, (engine, gradient, a, b) => engine.BoxIouBackward(gradient, a, b)),
            e => BoxDouble(e, (engine, gradient, a, b) => engine.BoxIouBackward(gradient, a, b)),
            ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);
        yield return HomogeneousOutputCase("GeneralizedBoxIouBackward[all-outputs]", "box-bwd", "GeneralizedBoxIouBackward",
            e => BoxFloat(e, (engine, gradient, a, b) => engine.GeneralizedBoxIouBackward(gradient, a, b)),
            e => BoxDouble(e, (engine, gradient, a, b) => engine.GeneralizedBoxIouBackward(gradient, a, b)),
            ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);
        yield return HomogeneousOutputCase("DistanceBoxIouBackward[all-outputs]", "box-bwd", "DistanceBoxIouBackward",
            e => BoxFloat(e, (engine, gradient, a, b) => engine.DistanceBoxIouBackward(gradient, a, b)),
            e => BoxDouble(e, (engine, gradient, a, b) => engine.DistanceBoxIouBackward(gradient, a, b)),
            ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);
        yield return HomogeneousOutputCase("CompleteBoxIouBackward[all-outputs]", "box-bwd", "CompleteBoxIouBackward",
            e => BoxFloat(e, (engine, gradient, a, b) => engine.CompleteBoxIouBackward(gradient, a, b)),
            e => BoxDouble(e, (engine, gradient, a, b) => engine.CompleteBoxIouBackward(gradient, a, b)),
            ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);

        var vertexFeatures = OpInput.Rand(7130, new[] { 5, 3 });
        var laplacian = OpInput.Rand(7131, new[] { 5, 5 }, -0.25, 0.25);
        var diffusionWeights = OpInput.Rand(7132, new[] { 4, 3 });
        var diffusionGradient = OpInput.Rand(7133, new[] { 5, 4 });
        yield return HomogeneousOutputCase("DiffusionConvBackward[all-outputs]", "conv-bwd", "DiffusionConvBackward",
            e =>
            {
                var result = e.DiffusionConvBackward(diffusionGradient.F(), vertexFeatures.F(), laplacian.F(), diffusionWeights.F(), 0.5f);
                return new[] { result.inputGrad, result.weightGrad, result.biasGrad };
            },
            e =>
            {
                var result = e.DiffusionConvBackward(diffusionGradient.D(), vertexFeatures.D(), laplacian.D(), diffusionWeights.D(), 0.5);
                return new[] { result.inputGrad, result.weightGrad, result.biasGrad };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);

        var rotations = OpInput.Rand(7140, new[] { 3, 4 }, -1.0, 1.0);
        var scales = OpInput.RandPositive(7141, new[] { 3, 3 }, 0.2, 1.5);
        var covarianceGradient = OpInput.Rand(7142, new[] { 3, 3, 3 });
        yield return HomogeneousOutputCase("ComputeGaussianCovarianceBackward[all-outputs]", "geometry-bwd", "ComputeGaussianCovarianceBackward",
            e =>
            {
                e.ComputeGaussianCovarianceBackward(rotations.F(), scales.F(), covarianceGradient.F(), out var rotationGradient, out var scaleGradient);
                return new[] { rotationGradient, scaleGradient };
            },
            e =>
            {
                e.ComputeGaussianCovarianceBackward(rotations.D(), scales.D(), covarianceGradient.D(), out var rotationGradient, out var scaleGradient);
                return new[] { rotationGradient, scaleGradient };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);

        var hashPositions = OpInput.Rand(7150, new[] { 5, 3 }, 0.0, 1.0);
        var hashTable0 = OpInput.Rand(7151, new[] { 16, 2 });
        var hashTable1 = OpInput.Rand(7152, new[] { 16, 2 });
        var hashGradient = OpInput.Rand(7153, new[] { 5, 4 });
        yield return HomogeneousOutputCase("MultiresolutionHashEncodingBackward[all-outputs]", "encoding-bwd", "MultiresolutionHashEncodingBackward",
            e => e.MultiresolutionHashEncodingBackward(hashPositions.F(), new[] { hashTable0.F(), hashTable1.F() }, 4, 2.0, 2, hashGradient.F()),
            e => e.MultiresolutionHashEncodingBackward(hashPositions.D(), new[] { hashTable0.D(), hashTable1.D() }, 4, 2.0, 2, hashGradient.D()),
            ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);
    }

    private static IEnumerable<OpCase> OutputContractSignalCases()
    {
        var real = OpInput.Rand(7170, new[] { 16 });
        var imaginary = OpInput.Rand(7171, new[] { 16 });

        yield return HomogeneousOutputCase("FFT[all-outputs]", "complex", "FFT",
            e =>
            {
                e.FFT(real.F(), imaginary.F(), out var outputReal, out var outputImaginary);
                return new[] { outputReal, outputImaginary };
            },
            e =>
            {
                e.FFT(real.D(), imaginary.D(), out var outputReal, out var outputImaginary);
                return new[] { outputReal, outputImaginary };
            }, ParityTol.Accum(4e-3));

        yield return HomogeneousOutputCase("IFFT[all-outputs]", "complex", "IFFT",
            e =>
            {
                e.IFFT(real.F(), imaginary.F(), out var outputReal, out var outputImaginary);
                return new[] { outputReal, outputImaginary };
            },
            e =>
            {
                e.IFFT(real.D(), imaginary.D(), out var outputReal, out var outputImaginary);
                return new[] { outputReal, outputImaginary };
            }, ParityTol.Accum(4e-3));

        var real2D = OpInput.Rand(7172, new[] { 4, 4 });
        var imaginary2D = OpInput.Rand(7173, new[] { 4, 4 });
        yield return HomogeneousOutputCase("FFT2D[all-outputs]", "complex", "FFT2D",
            e =>
            {
                e.FFT2D(real2D.F(), imaginary2D.F(), out var outputReal, out var outputImaginary);
                return new[] { outputReal, outputImaginary };
            },
            e =>
            {
                e.FFT2D(real2D.D(), imaginary2D.D(), out var outputReal, out var outputImaginary);
                return new[] { outputReal, outputImaginary };
            }, ParityTol.Accum(5e-3));

        yield return HomogeneousOutputCase("IFFT2D[all-outputs]", "complex", "IFFT2D",
            e =>
            {
                e.IFFT2D(real2D.F(), imaginary2D.F(), out var outputReal, out var outputImaginary);
                return new[] { outputReal, outputImaginary };
            },
            e =>
            {
                e.IFFT2D(real2D.D(), imaginary2D.D(), out var outputReal, out var outputImaginary);
                return new[] { outputReal, outputImaginary };
            }, ParityTol.Accum(5e-3));

        var waveform = OpInput.Rand(7180, new[] { 2, 32 });
        var window = OpInput.From(Enumerable.Range(0, 16)
            .Select(i => 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / 15.0)).ToArray(), new[] { 16 });
        yield return HomogeneousOutputCase("STFT[all-outputs]", "audio", "STFT",
            e =>
            {
                e.STFT(waveform.F(), 16, 4, window.F(), true, out var magnitude, out var phase);
                return new[] { magnitude, phase };
            },
            e =>
            {
                e.STFT(waveform.D(), 16, 4, window.D(), true, out var magnitude, out var phase);
                return new[] { magnitude, phase };
            }, ParityTol.Accum(5e-3),
            outputComparisons: new[]
            {
                TensorOutputComparison.Numeric,
                TensorOutputComparison.WrappedRadians(5e-3)
            });

        var complexReal = OpInput.Rand(7181, new[] { 4, 6 });
        var complexImaginary = OpInput.Rand(7182, new[] { 4, 6 });
        yield return HomogeneousOutputCase("NativeMagnitudeAndPhase[all-outputs]", "complex", "NativeMagnitudeAndPhase",
            e =>
            {
                var magnitude = e.NativeMagnitudeAndPhase(complexReal.CF(complexImaginary), out var phase);
                return new[] { magnitude, phase };
            },
            e =>
            {
                var magnitude = e.NativeMagnitudeAndPhase(complexReal.CD(complexImaginary), out var phase);
                return new[] { magnitude, phase };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.MixedElementTypes);

        var nodeFeatures = OpInput.Rand(7190, new[] { 1, 4, 6 });
        Tensor<int> EdgeSources() => new(new[] { 0, 1, 2, 3, 0, 1 }, new[] { 6 });
        Tensor<int> EdgeTargets() => new(new[] { 1, 2, 3, 0, 2, 3 }, new[] { 6 });
        var attentionSource = OpInput.Rand(7191, new[] { 6 });
        var attentionTarget = OpInput.Rand(7192, new[] { 6 });
        yield return HomogeneousOutputCase("GraphAttention[all-outputs]", "attention", "GraphAttention",
            e =>
            {
                var output = e.GraphAttention(nodeFeatures.F(), EdgeSources(), EdgeTargets(), attentionSource.F(), attentionTarget.F(), 0.2, out var coefficients);
                return new[] { output, coefficients };
            },
            e =>
            {
                var output = e.GraphAttention(nodeFeatures.D(), EdgeSources(), EdgeTargets(), attentionSource.D(), attentionTarget.D(), 0.2, out var coefficients);
                return new[] { output, coefficients };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.HeterogeneousInput);
    }

    private static IEnumerable<OpCase> OutputContractGeometryCases()
    {
        yield return HomogeneousOutputCase("GenerateCameraRays[all-outputs]", "geometry", "GenerateCameraRays",
            e =>
            {
                var result = e.GenerateCameraRays(
                    new Vector<float>(new[] { 0f, 0f, -2f }),
                    new Matrix<float>(new float[,] { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }),
                    3, 2, 2f);
                return new[] { result.origins, result.directions };
            },
            e =>
            {
                var result = e.GenerateCameraRays(
                    new Vector<double>(new[] { 0.0, 0.0, -2.0 }),
                    new Matrix<double>(new double[,] { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } }),
                    3, 2, 2.0);
                return new[] { result.origins, result.directions };
            }, ParityTol.Accum(1e-3), GraphCaptureExpectation.HostBoundary);

        var rayOrigins = OpInput.From(new[] { 0.0, 0.0, -2.0, 0.25, -0.25, -2.0 }, new[] { 2, 3 });
        var rayDirections = OpInput.From(new[] { 0.0, 0.0, 1.0, 0.1, 0.0, 0.995 }, new[] { 2, 3 });
        yield return HomogeneousOutputCase("SampleRayPoints[all-outputs]", "geometry", "SampleRayPoints",
            e =>
            {
                var result = e.SampleRayPoints(rayOrigins.F(), rayDirections.F(), 0.1f, 3f, 4, false);
                return new[] { result.positions, result.directions, result.tValues };
            },
            e =>
            {
                var result = e.SampleRayPoints(rayOrigins.D(), rayDirections.D(), 0.1, 3.0, 4, false);
                return new[] { result.positions, result.directions, result.tValues };
            }, ParityTol.Accum(1e-3),
            graphOutputDependencies: new[]
            {
                GraphOutputDependency.MutableInput,
                GraphOutputDependency.MutableInput,
                GraphOutputDependency.InputIndependent
            });

        Tensor<uint> Occupancy() => new(new[] { uint.MaxValue, uint.MaxValue }, new[] { 2 });
        yield return HeterogeneousOutputCase("SampleRaysWithOccupancy[all-outputs]", "geometry", "SampleRaysWithOccupancy",
            e =>
            {
                var result = e.SampleRaysWithOccupancy(
                    rayOrigins.F(), rayDirections.F(), Occupancy(), 4,
                    new Vector<float>(new[] { -1f, -1f, -1f }),
                    new Vector<float>(new[] { 1f, 1f, 1f }), 0.1f, 4f, 4);
                return new(new[] { result.positions, result.directions, result.tValues }, booleans: new[] { result.validMask });
            },
            e =>
            {
                var result = e.SampleRaysWithOccupancy(
                    rayOrigins.D(), rayDirections.D(), Occupancy(), 4,
                    new Vector<double>(new[] { -1.0, -1.0, -1.0 }),
                    new Vector<double>(new[] { 1.0, 1.0, 1.0 }), 0.1, 4.0, 4);
                return new(new[] { result.positions, result.directions, result.tValues }, booleans: new[] { result.validMask });
            }, ParityTol.Accum(1e-3),
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        var means3D = OpInput.From(new[]
        {
            -0.25, -0.20, 2.0,
             0.30,  0.10, 2.5,
             0.05, -0.35, 3.0
        }, new[] { 3, 3 });
        var covariances3D = OpInput.From(new[]
        {
            1.0, 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 0.9,
            0.8, 0.1, 0.0, 0.1, 1.2, 0.0, 0.0, 0.0, 1.0,
            1.3, 0.0, 0.1, 0.0, 0.7, 0.0, 0.1, 0.0, 1.1
        }, new[] { 3, 3, 3 });
        yield return HeterogeneousOutputCase("ProjectGaussians3DTo2D[all-outputs]", "geometry", "ProjectGaussians3DTo2D",
            e =>
            {
                var identity = new Matrix<float>(new float[,]
                {
                    { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 }
                });
                e.ProjectGaussians3DTo2D(means3D.F(), covariances3D.F(), identity, identity, 16, 12,
                    out var means2D, out var covariances2D, out var depths, out var visible);
                return new(new[] { means2D, covariances2D, depths }, booleans: new[] { visible });
            },
            e =>
            {
                var identity = new Matrix<double>(new double[,]
                {
                    { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 }
                });
                e.ProjectGaussians3DTo2D(means3D.D(), covariances3D.D(), identity, identity, 16, 12,
                    out var means2D, out var covariances2D, out var depths, out var visible);
                return new(new[] { means2D, covariances2D, depths }, booleans: new[] { visible });
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.HostBoundary,
            GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var means2DInput = OpInput.From(new[] { 2.5, 2.5, 5.0, 4.0, 6.5, 6.0 }, new[] { 3, 2 });
        var covariances2DInput = OpInput.From(new[] { 2.0, 0.0, 2.0, 2.5, 0.2, 2.0, 1.8, -0.1, 2.2 }, new[] { 3, 3 });
        var colors = OpInput.Rand(7210, new[] { 3, 3 }, 0.0, 1.0);
        var opacities = OpInput.RandPositive(7211, new[] { 3 }, 0.3, 0.9);
        var depths = OpInput.RandPositive(7212, new[] { 3 }, 0.5, 4.0);
        var imageGradient = OpInput.Rand(7213, new[] { 8, 8, 3 });
        yield return HomogeneousOutputCase("RasterizeGaussiansBackward[all-outputs]", "geometry-bwd", "RasterizeGaussiansBackward",
            e =>
            {
                e.RasterizeGaussiansBackward(means2DInput.F(), covariances2DInput.F(), colors.F(), opacities.F(), depths.F(),
                    8, 8, imageGradient.F(), 4, out var meansGradient, out var covarianceGradient,
                    out var colorGradient, out var opacityGradient);
                return new[] { meansGradient, covarianceGradient, colorGradient, opacityGradient };
            },
            e =>
            {
                e.RasterizeGaussiansBackward(means2DInput.D(), covariances2DInput.D(), colors.D(), opacities.D(), depths.D(),
                    8, 8, imageGradient.D(), 4, out var meansGradient, out var covarianceGradient,
                    out var colorGradient, out var opacityGradient);
                return new[] { meansGradient, covarianceGradient, colorGradient, opacityGradient };
            }, ParityTol.Accum(3e-3), GraphCaptureExpectation.BackwardKernel);

        var rgbSamples = OpInput.Rand(7220, new[] { 2, 4, 3 }, 0.0, 1.0);
        var densitySamples = OpInput.RandPositive(7221, new[] { 2, 4 }, 0.1, 1.5);
        var tValues = OpInput.From(new[] { 0.1, 0.5, 1.0, 1.8, 0.2, 0.6, 1.1, 2.0 }, new[] { 2, 4 });
        var renderedGradient = OpInput.Rand(7222, new[] { 2, 3 });
        yield return HomogeneousOutputCase("VolumeRenderingBackward[all-outputs]", "geometry-bwd", "VolumeRenderingBackward",
            e =>
            {
                e.VolumeRenderingBackward(rgbSamples.F(), densitySamples.F(), tValues.F(), renderedGradient.F(),
                    out var rgbGradient, out var densityGradient);
                return new[] { rgbGradient, densityGradient };
            },
            e =>
            {
                e.VolumeRenderingBackward(rgbSamples.D(), densitySamples.D(), tValues.D(), renderedGradient.D(),
                    out var rgbGradient, out var densityGradient);
                return new[] { rgbGradient, densityGradient };
            }, ParityTol.Accum(2e-3), GraphCaptureExpectation.BackwardKernel);
    }

    // Multi-output, complex and integer-typed PyTorch-parity ops (CpuEngine.Torch*), one case per generated
    // output or graph-capture contract.
    // Seeds 7300-7317: an unused range, one seed per input (7100-7117 were already the PReLU and RBF cases' seeds).
    private static IEnumerable<OpCase> TorchParityContractCases()
    {
        var x = OpInput.Rand(7300, new[] { 4, 6 });
        yield return HomogeneousOutputCase("TensorChunk[all-outputs]", "shape", "TensorChunk",
            e => e.TensorChunk(x.F(), 3, 1), e => e.TensorChunk(x.D(), 3, 1), ParityTol.Exact);
        yield return HomogeneousOutputCase("TensorSplitWithSizes[all-outputs]", "shape", "TensorSplitWithSizes",
            e => e.TensorSplitWithSizes(x.F(), new[] { 1, 2, 3 }, 1), e => e.TensorSplitWithSizes(x.D(), new[] { 1, 2, 3 }, 1), ParityTol.Exact);
        yield return HomogeneousOutputCase("TensorGradient[all-outputs]", "shape", "TensorGradient",
            e => e.TensorGradient(x.F()), e => e.TensorGradient(x.D()), ParityTol.Accum(1e-4));
        yield return HomogeneousOutputCase("TensorUnravelIndex[all-outputs]", "index", "TensorUnravelIndex",
            e => e.TensorUnravelIndex(new Tensor<float>(new float[] { 0, 5, 11, 7 }, new[] { 4 }), new[] { 3, 4 }),
            e => e.TensorUnravelIndex(new Tensor<double>(new double[] { 0, 5, 11, 7 }, new[] { 4 }), new[] { 3, 4 }), ParityTol.Exact,
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary,
            gpuReadbackContract: GpuReadbackContract.ElementValidation);
        yield return HomogeneousOutputCase("TensorStdMean[all-outputs]", "reduction", "TensorStdMean",
            e => { var (std, mean) = e.TensorStdMean(x.F(), new[] { 1 }); return new[] { std, mean }; },
            e => { var (std, mean) = e.TensorStdMean(x.D(), new[] { 1 }); return new[] { std, mean }; }, ParityTol.Accum(1e-5));
        yield return HomogeneousOutputCase("TensorVarMean[all-outputs]", "reduction", "TensorVarMean",
            e => { var (variance, mean) = e.TensorVarMean(x.F(), new[] { 1 }); return new[] { variance, mean }; },
            e => { var (variance, mean) = e.TensorVarMean(x.D(), new[] { 1 }); return new[] { variance, mean }; }, ParityTol.Accum(1e-5));

        // A stacked gradient hands each input a slice view of one storage. Backwards that negate a later slice, or
        // accumulate into an earlier one, once read or bound the shared storage from element 0 on the GPU.
        var sa = OpInput.Rand(7316, new[] { 2, 4 });
        var sb = OpInput.Rand(7317, new[] { 2, 4 });
        yield return new OpCase("TensorStack[x,-x]", "shape",
            e => { var x = sa.F(); return e.TensorStack(new[] { x, e.TensorNegate(x) }, 0); },
            e => { var x = sa.D(); return e.TensorStack(new[] { x, e.TensorNegate(x) }, 0); },
            ParityTol.Exact, opMethod: "TensorStack");
        yield return new OpCase("TensorStack[x,t-x]", "shape",
            e => { var x = sa.F(); return e.TensorStack(new[] { x, e.TensorSubtract(sb.F(), x) }, 0); },
            e => { var x = sa.D(); return e.TensorStack(new[] { x, e.TensorSubtract(sb.D(), x) }, 0); },
            ParityTol.Exact, opMethod: "TensorStack");
        var cellX = OpInput.Rand(7301, new[] { 2, 3 });
        var cellH = OpInput.Rand(7302, new[] { 2, 4 });
        var cellC = OpInput.Rand(7303, new[] { 2, 4 });
        var wIh = OpInput.Rand(7304, new[] { 16, 3 });
        var wHh = OpInput.Rand(7305, new[] { 16, 4 });
        yield return HomogeneousOutputCase("TensorLstmCell[all-outputs]", "recurrent", "TensorLstmCell",
            e => { var (h, c) = e.TensorLstmCell(cellX.F(), cellH.F(), cellC.F(), wIh.F(), wHh.F()); return new[] { h, c }; },
            e => { var (h, c) = e.TensorLstmCell(cellX.D(), cellH.D(), cellC.D(), wIh.D(), wHh.D()); return new[] { h, c }; }, ParityTol.Accum(1e-4));
        var gates = OpInput.Rand(7320, new[] { 2, 16 });
        yield return HomogeneousOutputCase("LstmCellFromGates[all-outputs]", "recurrent", "LstmCellFromGates",
            e => { var h = e.LstmCellFromGates(gates.F(), cellC.F(), out var c); return new[] { h, c }; },
            e => { var h = e.LstmCellFromGates(gates.D(), cellC.D(), out var c); return new[] { h, c }; }, ParityTol.Accum(1e-4));
        var seq = OpInput.Rand(7306, new[] { 3, 2, 3 });
        var gIh = OpInput.Rand(7307, new[] { 12, 3 });
        var gHh = OpInput.Rand(7308, new[] { 12, 4 });
        yield return HomogeneousOutputCase("TensorRecurrent[gru;all-outputs]", "recurrent", "TensorRecurrent",
            e => { var (o, h) = e.TensorRecurrent(AiDotNet.Tensors.Engines.DevicePrimitives.RnnCellType.Gru, seq.F(), null, new[] { gIh.F(), gHh.F() }, false, 1); return new[] { o, h }; },
            e => { var (o, h) = e.TensorRecurrent(AiDotNet.Tensors.Engines.DevicePrimitives.RnnCellType.Gru, seq.D(), null, new[] { gIh.D(), gHh.D() }, false, 1); return new[] { o, h }; }, ParityTol.Accum(1e-4));

        // The indexed pools max-reduce on the device; their int index output is assembled on the host from the
        // reduction's argmax (one transfer). A resident index path is tracked in #1112.
        var pool = OpInput.Rand(7309, new[] { 1, 2, 5, 7 });
        yield return HeterogeneousOutputCase("TensorAdaptiveMaxPoolWithIndices[all-outputs]", "pool", "TensorAdaptiveMaxPoolWithIndices",
            e => { var (o, i) = e.TensorAdaptiveMaxPoolWithIndices(pool.F(), new[] { 2, 3 }); return new(new[] { o }, new[] { i }); },
            e => { var (o, i) = e.TensorAdaptiveMaxPoolWithIndices(pool.D(), new[] { 2, 3 }); return new(new[] { o }, new[] { i }); }, ParityTol.Exact,
            gpuReadbackContract: GpuReadbackContract.LegacyHostOutput);
        yield return HeterogeneousOutputCase("TensorFractionalMaxPool[seed3;all-outputs]", "pool", "TensorFractionalMaxPool",
            e => { var (o, i) = e.TensorFractionalMaxPool(pool.F(), new[] { 2, 2 }, new[] { 3, 4 }, 3); return new(new[] { o }, new[] { i }); },
            e => { var (o, i) = e.TensorFractionalMaxPool(pool.D(), new[] { 2, 2 }, new[] { 3, 4 }, 3); return new(new[] { o }, new[] { i }); }, ParityTol.Exact,
            gpuReadbackContract: GpuReadbackContract.LegacyHostOutput);
        var line = OpInput.Rand(7310, new[] { 2, 3, 9 });
        yield return HeterogeneousOutputCase("TensorMaxPool1DWithIndices[all-outputs]", "pool", "TensorMaxPool1DWithIndices",
            e => { var (o, i) = e.TensorMaxPool1DWithIndices(line.F(), 3, 2, 1); return new(new[] { o }, new[] { i }); },
            e => { var (o, i) = e.TensorMaxPool1DWithIndices(line.D(), 3, 2, 1); return new(new[] { o }, new[] { i }); }, ParityTol.Exact,
            gpuReadbackContract: GpuReadbackContract.LegacyHostOutput);
        // Fill 0 rather than -1 so every entry is a valid id for the index projection; x has no zeros, so the 20 slots hold its first 20 positions.
        yield return new OpCase("TensorNonzeroStatic[4,6;size20]", "index",
            e => ProjectIndices(e, e.TensorNonzeroStatic(x.F(), 20, fillValue: 0), 16),
            e => ProjectIndicesDouble(e, e.TensorNonzeroStatic(x.D(), 20, fillValue: 0), 16),
            ParityTol.Exact, opMethod: "TensorNonzeroStatic",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput)
        {
            // Computed on the host under the GPU engine (one input transfer); native kernels are tracked in #1112.
            GpuReadbackContract = GpuReadbackContract.LegacyHostOutput
        };

        var re = OpInput.Rand(7311, new[] { 4, 6 });
        var im = OpInput.Rand(7312, new[] { 4, 6 });
        yield return new OpCase("TensorReal[4,6]", "complex", e => e.TensorReal(re.CF(im)), e => e.TensorReal(re.CD(im)),
            ParityTol.Exact, opMethod: "TensorReal", graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("TensorImag[4,6]", "complex", e => e.TensorImag(re.CF(im)), e => e.TensorImag(re.CD(im)),
            ParityTol.Exact, opMethod: "TensorImag", graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("TensorViewAsReal[4,6]", "complex", e => e.TensorViewAsReal(re.CF(im)), e => e.TensorViewAsReal(re.CD(im)),
            ParityTol.Exact, opMethod: "TensorViewAsReal", graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("TensorComplex[4,6]", "complex",
            e => ProjectComplex(e, e.TensorComplex(re.F(), im.F())), e => ProjectComplex(e, e.TensorComplex(re.D(), im.D())),
            ParityTol.Accum(1e-5), opMethod: "TensorComplex", graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        var pairs = OpInput.Rand(7313, new[] { 4, 3, 2 });
        yield return new OpCase("TensorViewAsComplex[4,3,2]", "complex",
            e => ProjectComplex(e, e.TensorViewAsComplex(pairs.F())), e => ProjectComplex(e, e.TensorViewAsComplex(pairs.D())),
            ParityTol.Accum(1e-5), opMethod: "TensorViewAsComplex", graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var pooled = OpInput.Rand(7314, new[] { 2, 3 });
        yield return new OpCase("TensorMaxUnpool[2,3->5]", "pool",
            e => e.TensorMaxUnpool(pooled.F(), new Tensor<int>(new[] { 0, 2, 4, 1, 3, 0 }, new[] { 2, 3 }), new[] { 5 }),
            e => e.TensorMaxUnpool(pooled.D(), new Tensor<int>(new[] { 0, 2, 4, 1, 3, 0 }, new[] { 2, 3 }), new[] { 5 }),
            ParityTol.Exact, opMethod: "TensorMaxUnpool", graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        var source = OpInput.Rand(7315, new[] { 3, 6 });
        yield return new OpCase("TensorIndexReduce[4,6;idx3;sum]", "index",
            e => e.TensorIndexReduce(x.F(), 0, new Tensor<int>(new[] { 0, 2, 0 }, new[] { 3 }), source.F(), ScatterReduceMode.Sum),
            e => e.TensorIndexReduce(x.D(), 0, new Tensor<int>(new[] { 0, 2, 0 }, new[] { 3 }), source.D(), ScatterReduceMode.Sum),
            ParityTol.Ulp(4), opMethod: "TensorIndexReduce", graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    private static IEnumerable<OpCase> OutputContractIndexCases()
    {
        var values = OpInput.From(new[]
        {
            4.0, -1.0, 7.0, 2.0, 5.0, 0.0,
            3.0,  8.0, 1.0, 6.0, 9.0, -2.0
        }, new[] { 2, 6 });

        yield return HeterogeneousOutputCase("TensorFrexp[all-outputs]", "arithmetic", "TensorFrexp",
            e =>
            {
                var result = e.TensorFrexp(values.F());
                return new(new[] { result.Mantissa }, new[] { result.Exponent });
            },
            e =>
            {
                var result = e.TensorFrexp(values.D());
                return new(new[] { result.Mantissa }, new[] { result.Exponent });
            }, ParityTol.Ulp(2, 1e-6));

        yield return HeterogeneousOutputCase("TensorSort[all-outputs]", "reduction", "TensorSort",
            e =>
            {
                var result = e.TensorSort(values.F(), 1, true);
                return new(new[] { result.Values }, new[] { result.Indices });
            },
            e =>
            {
                var result = e.TensorSort(values.D(), 1, true);
                return new(new[] { result.Values }, new[] { result.Indices });
            }, ParityTol.Exact,
            graphCaptureExpectation: GraphCaptureExpectation.Required,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput,
            graphCaptureRecordsMixedSignature: true);

        yield return HeterogeneousOutputCase("TensorTopK[all-outputs]", "reduction", "TensorTopK",
            e =>
            {
                var result = e.TensorTopK(values.F(), 3, 1, out var indices);
                return new(new[] { result }, new[] { indices });
            },
            e =>
            {
                var result = e.TensorTopK(values.D(), 3, 1, out var indices);
                return new(new[] { result }, new[] { indices });
            }, ParityTol.Exact,
            graphCaptureExpectation: GraphCaptureExpectation.Required,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput,
            graphCaptureRecordsMixedSignature: true);

        yield return HeterogeneousOutputCase("TensorTemperatureSoftmaxTopK[all-outputs]", "reduction", "TensorTemperatureSoftmaxTopK",
            e =>
            {
                var (topProbs, topIndices) = e.TensorTemperatureSoftmaxTopK(values.F(), 1.5, 3);
                return new(new[] { topProbs }, new[] { topIndices });
            },
            e =>
            {
                var (topProbs, topIndices) = e.TensorTemperatureSoftmaxTopK(values.D(), 1.5, 3);
                return new(new[] { topProbs }, new[] { topIndices });
            }, ParityTol.Accum(1e-5),
            graphCaptureExpectation: GraphCaptureExpectation.Required,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput,
            graphCaptureRecordsMixedSignature: true);

        yield return HeterogeneousOutputCase("TopK[all-outputs]", "reduction", "TopK",
            e =>
            {
                var result = e.TopK(values.F(), 3, 1, true);
                return new(new[] { result.values }, new[] { result.indices });
            },
            e =>
            {
                var result = e.TopK(values.D(), 3, 1, true);
                return new(new[] { result.values }, new[] { result.indices });
            }, ParityTol.Exact);

        var repeated = OpInput.From(new[] { 3.0, 1.0, 3.0, 2.0, 1.0, 1.0, 4.0 }, new[] { 7 });
        yield return HeterogeneousOutputCase("TensorUniqueWithInfo[all-outputs]", "set", "TensorUniqueWithInfo",
            e =>
            {
                var result = e.TensorUniqueWithInfo(repeated.F(), true, true, true);
                return new(new[] { result.Values }, new[] { result.Inverse!, result.Counts! });
            },
            e =>
            {
                var result = e.TensorUniqueWithInfo(repeated.D(), true, true, true);
                return new(new[] { result.Values }, new[] { result.Inverse!, result.Counts! });
            }, ParityTol.Exact, GraphCaptureExpectation.DataDependentOutputShape,
            GraphCaptureSignatureConstraint.HeterogeneousOutput,
            GpuReadbackContract.DynamicResultShape);

        var runs = OpInput.From(new[] { 3.0, 3.0, 1.0, 1.0, 1.0, 4.0, 2.0, 2.0 }, new[] { 8 });
        yield return HeterogeneousOutputCase("TensorUniqueConsecutiveWithInfo[all-outputs]", "set", "TensorUniqueConsecutiveWithInfo",
            e =>
            {
                var result = e.TensorUniqueConsecutiveWithInfo(runs.F(), true, true);
                return new(new[] { result.Values }, new[] { result.Inverse!, result.Counts! });
            },
            e =>
            {
                var result = e.TensorUniqueConsecutiveWithInfo(runs.D(), true, true);
                return new(new[] { result.Values }, new[] { result.Inverse!, result.Counts! });
            }, ParityTol.Exact, GraphCaptureExpectation.DataDependentOutputShape,
            GraphCaptureSignatureConstraint.HeterogeneousOutput,
            GpuReadbackContract.DynamicResultShape);

        var pool2 = OpInput.Rand(7020, new[] { 1, 2, 4, 4 });
        yield return HeterogeneousOutputCase("MaxPool2DWithTensorIndices[all-outputs]", "pool", "MaxPool2DWithTensorIndices",
            e =>
            {
                var result = e.MaxPool2DWithTensorIndices(pool2.F(), new[] { 2, 2 }, new[] { 2, 2 }, out var indices);
                return new(new[] { result }, new[] { indices });
            },
            e =>
            {
                var result = e.MaxPool2DWithTensorIndices(pool2.D(), new[] { 2, 2 }, new[] { 2, 2 }, out var indices);
                return new(new[] { result }, new[] { indices });
            }, ParityTol.Exact);

        var pool3 = OpInput.Rand(7021, new[] { 1, 2, 4, 4, 4 });
        yield return HeterogeneousOutputCase("MaxPool3DWithTensorIndices[all-outputs]", "pool", "MaxPool3DWithTensorIndices",
            e =>
            {
                var result = e.MaxPool3DWithTensorIndices(pool3.F(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out var indices);
                return new(new[] { result }, new[] { indices });
            },
            e =>
            {
                var result = e.MaxPool3DWithTensorIndices(pool3.D(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out var indices);
                return new(new[] { result }, new[] { indices });
            }, ParityTol.Exact);

        var reduce = OpInput.Rand(7022, new[] { 2, 3, 4 });
        yield return HeterogeneousOutputCase("ReduceMaxWithTensorIndices[all-outputs]", "reduction", "ReduceMaxWithTensorIndices",
            e =>
            {
                var result = e.ReduceMaxWithTensorIndices(reduce.F(), new[] { 0, 2 }, false, out var indices);
                return new(new[] { result }, new[] { indices });
            },
            e =>
            {
                var result = e.ReduceMaxWithTensorIndices(reduce.D(), new[] { 0, 2 }, false, out var indices);
                return new(new[] { result }, new[] { indices });
            }, ParityTol.Exact);

        var scatter = OpInput.From(Enumerable.Range(0, 24).Select(i => (double)(i + 1)).ToArray(), new[] { 4, 6 });
        Tensor<int> ScatterIndices() => new(new[] { 0, 1, 2, 3 }, new[] { 4 });
        yield return HeterogeneousOutputCase("ScatterMean[all-outputs]", "index", "ScatterMean",
            e =>
            {
                var result = e.ScatterMean(scatter.F(), ScatterIndices(), out var counts, 0, 4);
                return new(new[] { result }, new[] { counts! });
            },
            e =>
            {
                var result = e.ScatterMean(scatter.D(), ScatterIndices(), out var counts, 0, 4);
                return new(new[] { result }, new[] { counts! });
            }, ParityTol.Ulp(16, 1e-6));
        yield return HeterogeneousOutputCase("ScatterMax[all-outputs]", "index", "ScatterMax",
            e =>
            {
                var result = e.ScatterMax(scatter.F(), ScatterIndices(), out var argmax, 0, 4);
                return new(new[] { result }, new[] { argmax! });
            },
            e =>
            {
                var result = e.ScatterMax(scatter.D(), ScatterIndices(), out var argmax, 0, 4);
                return new(new[] { result }, new[] { argmax! });
            }, ParityTol.Exact);
    }

    public static IEnumerable<OpCase> RandomAndHostContractPending()
    {
        yield return new OpCase("TensorRandomUniform[4,8;range-invariant]", "random",
            e => ValidateUnitInterval(e, e.TensorRandomUniform<float>(new[] { 4, 8 })),
            e => ValidateUnitInterval(e, e.TensorRandomUniform<double>(new[] { 4, 8 })),
            ParityTol.Exact, opMethod: "TensorRandomUniform",
            graphCaptureExpectation: GraphCaptureExpectation.NonDeterministic);

        yield return new OpCase("TensorRandomUniformRange[20000;seeded-exact]", "random",
            e => e.TensorRandomUniformRange(new[] { 20000 }, -2f, 2f, 0),
            e => e.TensorRandomUniformRange(new[] { 20000 }, -2.0, 2.0, 0),
            ParityTol.Exact, opMethod: "TensorRandomUniformRange",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        yield return new OpCase("TensorRandomNormal[4,8;std0]", "random",
            e => e.TensorRandomNormal(new[] { 4, 8 }, 1.25f, 0f),
            e => e.TensorRandomNormal(new[] { 4, 8 }, 1.25, 0.0),
            ParityTol.Exact, opMethod: "TensorRandomNormal",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        yield return new OpCase("TensorDropoutMask[4,8;p0;seed]", "random",
            e => e.TensorDropoutMask(new[] { 4, 8 }, 0f, 1.75f, 991),
            e => e.TensorDropoutMask(new[] { 4, 8 }, 0.0, 1.75, 991),
            ParityTol.Exact, opMethod: "TensorDropoutMask",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        yield return new OpCase("TensorDropoutMask[20000;p0.4;seeded-exact]", "random",
            e => e.TensorDropoutMask(new[] { 20000 }, 0.4f, 1.75f, 992),
            e => e.TensorDropoutMask(new[] { 20000 }, (double)0.4f, 1.75, 992),
            ParityTol.Exact, opMethod: "TensorDropoutMask",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        var singletonLogits = OpInput.Rand(6120, new[] { 4, 1 });
        yield return new OpCase("GumbelSoftmax[4,1;singleton-axis]", "random",
            e => e.GumbelSoftmax(singletonLogits.F(), 0.7, false, 1),
            e => e.GumbelSoftmax(singletonLogits.D(), 0.7, false, 1),
            ParityTol.Exact, opMethod: "GumbelSoftmax",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        var categoricalProbabilitiesData = new double[64];
        categoricalProbabilitiesData[0] = 1.0;
        categoricalProbabilitiesData[32] = 1.0;
        var categoricalProbabilities = OpInput.From(
            categoricalProbabilitiesData, new[] { 2, 32 });
        yield return new OpCase("TensorCategoricalSample[2,32;seeded-onehot]", "random",
            e => e.TensorCategoricalSample(categoricalProbabilities.F(), -1, 42),
            e => e.TensorCategoricalSample(categoricalProbabilities.D(), -1, 42),
            ParityTol.Exact, opMethod: "TensorCategoricalSample",
            graphCaptureExpectation: GraphCaptureExpectation.NonDeterministic);

        var constantSamples = OpInput.From(Enumerable.Repeat(2.0, 8).ToArray(), new[] { 2, 4 });
        var importanceWeights = OpInput.From(
            new[] { 1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0 }, new[] { 2, 4 });
        yield return new OpCase("ImportanceSampling[2,4->5;constant-t]", "random",
            e => e.ImportanceSampling(constantSamples.F(), importanceWeights.F(), 5),
            e => e.ImportanceSampling(constantSamples.D(), importanceWeights.D(), 5),
            ParityTol.Exact, opMethod: "ImportanceSampling",
            graphCaptureExpectation: GraphCaptureExpectation.NonDeterministic);

        var mapInput = OpInput.From(
            new[] { -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0 }, new[] { 2, 4 });
        yield return new OpCase("TensorMap[2,4;managed-square-plus-one]", "host-contract",
            e => e.TensorMap(mapInput.F(), x => x * x + 1f),
            e => e.TensorMap(mapInput.D(), x => x * x + 1.0),
            ParityTol.Exact, opMethod: "TensorMap",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary)
        {
            GpuProbeExpectation = GpuProbeExpectation.HostContract,
            GpuHostContractReason = "The public signature accepts an arbitrary managed Func<T,T> with no serializable expression or shader IR."
        };

        byte[] Png() => Convert.FromBase64String(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=");
        yield return new OpCase("ImageDecode[png;1x1]", "host-contract",
            e => ProjectBytes(e, e.ImageDecode(Png(), ImageFormat.Png)),
            e => ProjectBytesDouble(e, e.ImageDecode(Png(), ImageFormat.Png)),
            ParityTol.Exact, opMethod: "ImageDecode",
            graphCaptureExpectation: GraphCaptureExpectation.HostBoundary)
        {
            GpuProbeExpectation = GpuProbeExpectation.HostContract,
            GpuHostContractReason = "Compressed host byte[] decoding and its data-dependent HWC shape are a host codec boundary."
        };
    }

    private static Tensor<T> ValidateUnitInterval<T>(IEngine engine, Tensor<T> values)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        using (values)
        using (var below = engine.TensorLessThan(values, ops.Zero))
        using (var above = engine.TensorGreaterThan(values, ops.One))
            return engine.TensorAdd(below, above);
    }

    public static IEnumerable<OpCase> DeterministicDiscretePending()
    {
        var boxes = OpInput.From(new[]
        {
            0.0, 0.0, 2.0, 2.0,
            0.25, 0.25, 2.25, 2.25,
            3.0, 3.0, 5.0, 5.0,
            3.25, 3.25, 5.25, 5.25,
            0.0, 3.0, 2.0, 5.0,
            6.0, 0.0, 8.0, 2.0,
        }, new[] { 6, 4 });
        var scores = OpInput.From(new[] { 0.90, 0.80, 0.70, 0.60, 0.95, 0.50 }, new[] { 6 });
        Tensor<int> ClassIds() => new Tensor<int>(new[] { 0, 1, 0, 0, 1, 0 }, new[] { 6 });
        yield return new OpCase("Nms[6;thr0.5]", "detection",
            e => ProjectIndices(e, e.Nms(boxes.F(), scores.F(), 0.5), 16),
            e => ProjectIndicesDouble(e, e.Nms(boxes.D(), scores.D(), 0.5), 16),
            ParityTol.Exact, opMethod: "Nms", gpuMinimumKernelLaunches: 2)
        {
            GraphCaptureExpectation = GraphCaptureExpectation.DataDependentOutputShape,
            GraphCaptureSignatureConstraint = GraphCaptureSignatureConstraint.HeterogeneousOutput,
            GpuReadbackContract = GpuReadbackContract.DynamicResultShape
        };
        yield return new OpCase("BatchedNms[6;2class;thr0.5]", "detection",
            e => ProjectIndices(e, e.BatchedNms(boxes.F(), scores.F(), ClassIds(), 0.5), 16),
            e => ProjectIndicesDouble(e, e.BatchedNms(boxes.D(), scores.D(), ClassIds(), 0.5), 16),
            ParityTol.Exact, opMethod: "BatchedNms", gpuMinimumKernelLaunches: 2)
        {
            GraphCaptureExpectation = GraphCaptureExpectation.DataDependentOutputShape,
            GraphCaptureSignatureConstraint = GraphCaptureSignatureConstraint.HeterogeneousInput,
            GpuReadbackContract = GpuReadbackContract.DynamicResultShape
        };

        var masks = OpInput.From(new[]
        {
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 1.0, 1.0, 0.0,
            0.0, 1.0, 1.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,

            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
        }, new[] { 2, 4, 5 });
        yield return new OpCase("MasksToBoxes[2,4,5]", "detection",
            e => ProjectIndices(e, e.MasksToBoxes(masks.F()), 16),
            e => ProjectIndicesDouble(e, e.MasksToBoxes(masks.D()), 16),
            ParityTol.Exact, opMethod: "MasksToBoxes", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var histogramInput = OpInput.From(new[]
        {
            -1.0, 0.0, 0.5, 1.0, 1.5, 2.0,
             2.5, 3.0, 3.5, 4.0, 5.0, double.NaN,
        }, new[] { 12 });
        yield return new OpCase("TensorHistogram[12;4bins]", "statistics",
            e => ProjectIndices(e, e.TensorHistogram(histogramInput.F(), 4, 0f, 4f), 32),
            e => ProjectIndicesDouble(e, e.TensorHistogram(histogramInput.D(), 4, 0.0, 4.0), 32),
            ParityTol.Exact, opMethod: "TensorHistogram", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var samples = OpInput.From(new[]
        {
             0.0, 0.0,
             0.5, 0.5,
             1.0, 1.0,
             1.5, 2.5,
             2.0, 3.0,
            -1.0, 1.0,
             1.0, 4.0,
             double.NaN, 1.0,
        }, new[] { 8, 2 });
        yield return new OpCase("TensorHistogramDD[8,2;2x3bins]", "statistics",
            e => ProjectIndices(e, e.TensorHistogramDD(samples.F(), new[] { 2, 3 },
                new[] { 0f, 0f }, new[] { 2f, 3f }), 32),
            e => ProjectIndicesDouble(e, e.TensorHistogramDD(samples.D(), new[] { 2, 3 },
                new[] { 0.0, 0.0 }, new[] { 2.0, 3.0 }), 32),
            ParityTol.Exact, opMethod: "TensorHistogramDD", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        Tensor<int> BinValues() => new Tensor<int>(new[] { 0, 2, 1, 2, 5, 2, 5, 0 }, new[] { 8 });
        yield return new OpCase("TensorBinCount[8;min8]", "statistics",
            e => ProjectIndices(e, e.TensorBinCount(BinValues(), 8), 16),
            e => ProjectIndicesDouble(e, e.TensorBinCount(BinValues(), 8), 16),
            ParityTol.Exact, opMethod: "TensorBinCount", gpuMinimumKernelLaunches: 2)
        {
            GraphCaptureExpectation = GraphCaptureExpectation.DataDependentOutputShape,
            GpuReadbackContract = GpuReadbackContract.DynamicResultShape
        };

        var audio = OpInput.From(
            new[] { -1.0, -0.75, -0.5, -0.1, 0.0, 0.1, 0.5, 0.75, 1.0 }, new[] { 9 });
        yield return new OpCase("MuLawEncoding[9;q256]", "audio",
            e => ProjectIndices(e, e.MuLawEncoding(audio.F(), 256), 256),
            e => ProjectIndicesDouble(e, e.MuLawEncoding(audio.D(), 256), 256),
            ParityTol.Exact, opMethod: "MuLawEncoding", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        Tensor<byte> Packed() => new Tensor<byte>(new byte[]
        {
            0x12, 0x34, 0x56,
            0x78, 0x9A, 0xBC,
            0xDE, 0xF0, 0x11,
            0x22, 0x33, 0x44,
        }, new[] { 4, 3 });
        Tensor<int> PackedIndices() => new Tensor<int>(new[] { 2, 0 }, new[] { 2 });
        Tensor<byte> PackedUpdates() => new Tensor<byte>(
            new byte[] { 0xAA, 0xBB, 0xCC, 0x10, 0x20, 0x30 }, new[] { 2, 3 });
        yield return new OpCase("TensorGatherPacked[4,3;idx2;vpb2]", "index",
            e => ProjectBytes(e, e.TensorGatherPacked(Packed(), PackedIndices(), 0, 2)),
            e => ProjectBytesDouble(e, e.TensorGatherPacked(Packed(), PackedIndices(), 0, 2)),
            ParityTol.Exact, opMethod: "TensorGatherPacked", gpuMinimumKernelLaunches: 2);
        yield return new OpCase("TensorScatterPacked[4,3;idx2;vpb2]", "index",
            e => ProjectBytes(e, e.TensorScatterPacked(Packed(), PackedIndices(), PackedUpdates(), 0, 2)),
            e => ProjectBytesDouble(e, e.TensorScatterPacked(Packed(), PackedIndices(), PackedUpdates(), 0, 2)),
            ParityTol.Exact, opMethod: "TensorScatterPacked", gpuMinimumKernelLaunches: 2);
    }

    private static Tensor<float> ProjectBytes(IEngine engine, Tensor<byte> values)
    {
        var tableData = Enumerable.Range(0, 256).Select(i => (float)i).ToArray();
        using (values)
        using (var table = new Tensor<float>(tableData, new[] { 256, 1 }))
            return engine.TensorEmbeddingLookup(table, values);
    }

    private static Tensor<double> ProjectBytesDouble(IEngine engine, Tensor<byte> values)
    {
        var tableData = Enumerable.Range(0, 256).Select(i => (double)i).ToArray();
        using (values)
        using (var table = new Tensor<double>(tableData, new[] { 256, 1 }))
            return engine.TensorEmbeddingLookup(table, values);
    }

    public static IEnumerable<OpCase> IntegerIndexPending()
    {
        var extrema = OpInput.From(new[]
        {
             3.0, -2.0,  9.0,  1.0,  5.0,
            -4.0,  7.0,  2.0,  8.0, -1.0,
             6.0,  0.0, -3.0,  4.0, 10.0,
        }, new[] { 3, 5 });
        yield return new OpCase("TensorArgMax[3,5;ax1]", "index",
            e => ProjectIndices(e, e.TensorArgMax(extrema.F(), 1), 16),
            e => ProjectIndicesDouble(e, e.TensorArgMax(extrema.D(), 1), 16),
            ParityTol.Exact, opMethod: "TensorArgMax", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("TensorArgMin[3,5;ax1]", "index",
            e => ProjectIndices(e, e.TensorArgMin(extrema.F(), 1), 16),
            e => ProjectIndicesDouble(e, e.TensorArgMin(extrema.D(), 1), 16),
            ParityTol.Exact, opMethod: "TensorArgMin", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var sortable = OpInput.From(new[]
        {
             4.0, -1.0, 8.0, 2.0, 7.0, 0.0, 5.0, 3.0,
            -3.0,  6.0, 1.0, 9.0, 2.5, 8.0, 4.0, 0.5,
        }, new[] { 2, 8 });
        yield return new OpCase("TensorArgsort[2,8;asc]", "index",
            e => ProjectIndices(e, e.TensorArgsort(sortable.F(), 1), 16),
            e => ProjectIndicesDouble(e, e.TensorArgsort(sortable.D(), 1), 16),
            ParityTol.Exact, opMethod: "TensorArgsort", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("ArgSort[2,8;desc]", "index",
            e => ProjectIndices(e, e.ArgSort(sortable.F(), 1, true), 16),
            e => ProjectIndicesDouble(e, e.ArgSort(sortable.D(), 1, true), 16),
            ParityTol.Exact, opMethod: "ArgSort", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var sorted = OpInput.From(new[] { -4.0, -1.0, 0.0, 2.0, 5.0, 9.0 }, new[] { 6 });
        var queries = OpInput.From(new[] { -5.0, -1.0, 1.0, 2.0, 9.0, 10.0 }, new[] { 2, 3 });
        yield return new OpCase("TensorSearchSorted[6;2,3;right]", "index",
            e => ProjectIndices(e, e.TensorSearchSorted(sorted.F(), queries.F(), true), 16),
            e => ProjectIndicesDouble(e, e.TensorSearchSorted(sorted.D(), queries.D(), true), 16),
            ParityTol.Exact, opMethod: "TensorSearchSorted", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("TensorBucketize[2,3;6;left]", "index",
            e => ProjectIndices(e, e.TensorBucketize(queries.F(), sorted.F()), 16),
            e => ProjectIndicesDouble(e, e.TensorBucketize(queries.D(), sorted.D()), 16),
            ParityTol.Exact, opMethod: "TensorBucketize", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var sparse = OpInput.From(new[]
        {
            0.0, 2.0, -0.0, -3.0,
            4.0, 0.0,  5.0,  0.0,
            0.0, 6.0,  0.0,  7.0,
        }, new[] { 3, 4 });
        yield return new OpCase("TensorNonzero[3,4;6nz]", "index",
            e => ProjectIndices(e, e.TensorNonzero(sparse.F()), 16),
            e => ProjectIndicesDouble(e, e.TensorNonzero(sparse.D()), 16),
            ParityTol.Exact, opMethod: "TensorNonzero", gpuMinimumKernelLaunches: 2)
        {
            GraphCaptureExpectation = GraphCaptureExpectation.DataDependentOutputShape,
            GraphCaptureSignatureConstraint = GraphCaptureSignatureConstraint.HeterogeneousOutput,
            GpuReadbackContract = GpuReadbackContract.DynamicResultShape
        };

        var vertices = OpInput.From(new[]
        {
             1.0,  1.0,  1.0,
            -1.0, -1.0,  1.0,
            -1.0,  1.0, -1.0,
             1.0, -1.0, -1.0,
        }, new[] { 4, 3 });
        Tensor<int> Faces() => new Tensor<int>(new[]
        {
            0, 1, 2,
            0, 3, 1,
            0, 2, 3,
            1, 3, 2,
        }, new[] { 4, 3 });
        yield return new OpCase("GenerateSpiralIndices[tetra4;len3]", "index",
            e => ProjectIndices(e, e.GenerateSpiralIndices(vertices.F(), Faces(), 3), 16),
            e => ProjectIndicesDouble(e, e.GenerateSpiralIndices(vertices.D(), Faces(), 3), 16),
            ParityTol.Exact, opMethod: "GenerateSpiralIndices", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    private static Tensor<float> ProjectIndices(IEngine engine, Tensor<int> indices, int vocabularySize)
    {
        var tableData = Enumerable.Range(0, vocabularySize).Select(i => (float)i).ToArray();
        using (indices)
        using (var table = new Tensor<float>(tableData, new[] { vocabularySize, 1 }))
            return engine.TensorEmbeddingLookup(table, indices);
    }

    private static Tensor<double> ProjectIndicesDouble(IEngine engine, Tensor<int> indices, int vocabularySize)
    {
        var tableData = Enumerable.Range(0, vocabularySize).Select(i => (double)i).ToArray();
        using (indices)
        using (var table = new Tensor<double>(tableData, new[] { vocabularySize, 1 }))
            return engine.TensorEmbeddingLookup(table, indices);
    }

    public static IEnumerable<OpCase> TensorPredicatePending()
    {
        var equalLeft = OpInput.From(
            new[] { 0.0, 3.0, 3.000000238418579, 1.0, double.NaN, double.PositiveInfinity, double.NegativeInfinity, -0.0 },
            new[] { 8 });
        var equalRight = OpInput.From(
            new[] { 1e-8, 2.0, 3.0, 1.0, double.NaN, double.PositiveInfinity, double.PositiveInfinity, 0.0 },
            new[] { 8 });
        yield return new OpCase("TensorEq[8;nan-inf]", "comparison",
            e => ProjectBits(e, e.TensorEq(equalLeft.F(), equalRight.F())),
            e => ProjectBitsDouble(e, e.TensorEq(equalLeft.D(), equalRight.D())),
            ParityTol.Exact, opMethod: "TensorEq", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("TensorEqScalar[8;3]", "comparison",
            e => ProjectBits(e, e.TensorEqScalar(equalLeft.F(), 3f)),
            e => ProjectBitsDouble(e, e.TensorEqScalar(equalLeft.D(), 3.0)),
            ParityTol.Exact, opMethod: "TensorEqScalar", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("TensorIsClose[8;equalNan]", "comparison",
            e => ProjectBits(e, e.TensorIsClose(equalLeft.F(), equalRight.F(), 1e-5f, 1e-8f, true)),
            e => ProjectBitsDouble(e, e.TensorIsClose(equalLeft.D(), equalRight.D(), 1e-5, 1e-8, true)),
            ParityTol.Exact, opMethod: "TensorIsClose", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("TensorIsFinite[8;nan-inf]", "comparison",
            e => ProjectBits(e, e.TensorIsFinite(equalLeft.F())),
            e => ProjectBitsDouble(e, e.TensorIsFinite(equalLeft.D())),
            ParityTol.Exact, opMethod: "TensorIsFinite", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("TensorIsNan[8;nan-inf]", "comparison",
            e => ProjectBits(e, e.TensorIsNan(equalLeft.F())),
            e => ProjectBitsDouble(e, e.TensorIsNan(equalLeft.D())),
            ParityTol.Exact, opMethod: "TensorIsNan", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("TensorIsInf[8;nan-inf]", "comparison",
            e => ProjectBits(e, e.TensorIsInf(equalLeft.F())),
            e => ProjectBitsDouble(e, e.TensorIsInf(equalLeft.D())),
            ParityTol.Exact, opMethod: "TensorIsInf", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var elements = OpInput.From(new[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }, new[] { 2, 3 });
        var testElements = OpInput.From(new[] { 5.0, 2.0, 9.0, 4.0 }, new[] { 4 });
        yield return new OpCase("TensorIsIn[2,3;4]", "comparison",
            e => ProjectBits(e, e.TensorIsIn(elements.F(), testElements.F())),
            e => ProjectBitsDouble(e, e.TensorIsIn(elements.D(), testElements.D())),
            ParityTol.Exact, opMethod: "TensorIsIn", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        Bit[] maskA = { true, true, false, false, true, false, true, false };
        Bit[] maskB = { true, false, true, false, false, true, true, false };
        Tensor<Bit> A() => new Tensor<Bit>((Bit[])maskA.Clone(), new[] { 2, 4 });
        Tensor<Bit> B() => new Tensor<Bit>((Bit[])maskB.Clone(), new[] { 2, 4 });
        yield return new OpCase("TensorLogicalAnd[2,4]", "comparison",
            e => ProjectBits(e, e.TensorLogicalAnd(A(), B())),
            e => ProjectBitsDouble(e, e.TensorLogicalAnd(A(), B())),
            ParityTol.Exact, opMethod: "TensorLogicalAnd", gpuMinimumKernelLaunches: 2);
        yield return new OpCase("TensorLogicalOr[2,4]", "comparison",
            e => ProjectBits(e, e.TensorLogicalOr(A(), B())),
            e => ProjectBitsDouble(e, e.TensorLogicalOr(A(), B())),
            ParityTol.Exact, opMethod: "TensorLogicalOr", gpuMinimumKernelLaunches: 2);
        yield return new OpCase("TensorLogicalXor[2,4]", "comparison",
            e => ProjectBits(e, e.TensorLogicalXor(A(), B())),
            e => ProjectBitsDouble(e, e.TensorLogicalXor(A(), B())),
            ParityTol.Exact, opMethod: "TensorLogicalXor", gpuMinimumKernelLaunches: 2);
        yield return new OpCase("TensorLogicalNot[2,4]", "comparison",
            e => ProjectBits(e, e.TensorLogicalNot(A())),
            e => ProjectBitsDouble(e, e.TensorLogicalNot(A())),
            ParityTol.Exact, opMethod: "TensorLogicalNot", gpuMinimumKernelLaunches: 2);
    }

    private static Tensor<float> ProjectBits(IEngine engine, Tensor<Bit> value)
    {
        int[] shape = value.Shape.ToArray();
        using (value)
        using (var zeros = new Tensor<float>(new float[value.Length], shape))
        using (var ones = new Tensor<float>(Enumerable.Repeat(1f, value.Length).ToArray(), shape))
            return engine.TensorWhere(value, ones, zeros);
    }

    private static Tensor<double> ProjectBitsDouble(IEngine engine, Tensor<Bit> value)
    {
        int[] shape = value.Shape.ToArray();
        using (value)
        using (var zeros = new Tensor<double>(new double[value.Length], shape))
        using (var ones = new Tensor<double>(Enumerable.Repeat(1.0, value.Length).ToArray(), shape))
            return engine.TensorWhere(value, ones, zeros);
    }

    public static IEnumerable<OpCase> MultiOutputPending()
    {
        var split = OpInput.Rand(6090, new[] { 4, 6 });
        yield return new OpCase("TensorSplit[4,6;3;ax1]", "shape",
            e => ProjectMany(e, e.TensorSplit(split.F(), 3, 1)),
            e => ProjectMany(e, e.TensorSplit(split.D(), 3, 1)),
            ParityTol.Exact, opMethod: "TensorSplit", gpuMinimumKernelLaunches: 2);

        var uneven = OpInput.Rand(6091, new[] { 4, 7 });
        yield return new OpCase("TensorTensorSplit[4,7;3;ax1]", "shape",
            e => ProjectMany(e, e.TensorTensorSplit(uneven.F(), 3, 1)),
            e => ProjectMany(e, e.TensorTensorSplit(uneven.D(), 3, 1)),
            ParityTol.Exact, opMethod: "TensorTensorSplit", gpuMinimumKernelLaunches: 2);
        yield return new OpCase("TensorHSplit[4,6;3]", "shape",
            e => ProjectMany(e, e.TensorHSplit(split.F(), 3)),
            e => ProjectMany(e, e.TensorHSplit(split.D(), 3)),
            ParityTol.Exact, opMethod: "TensorHSplit", gpuMinimumKernelLaunches: 2);

        var vertical = OpInput.Rand(6092, new[] { 6, 4 });
        yield return new OpCase("TensorVSplit[6,4;3]", "shape",
            e => ProjectMany(e, e.TensorVSplit(vertical.F(), 3)),
            e => ProjectMany(e, e.TensorVSplit(vertical.D(), 3)),
            ParityTol.Exact, opMethod: "TensorVSplit", gpuMinimumKernelLaunches: 2);

        var depth = OpInput.Rand(6093, new[] { 2, 3, 6 });
        yield return new OpCase("TensorDSplit[2,3,6;3]", "shape",
            e => ProjectMany(e, e.TensorDSplit(depth.F(), 3)),
            e => ProjectMany(e, e.TensorDSplit(depth.D(), 3)),
            ParityTol.Exact, opMethod: "TensorDSplit", gpuMinimumKernelLaunches: 2);

        var unstack = OpInput.Rand(6094, new[] { 2, 3, 4 });
        yield return new OpCase("TensorUnstack[2,3,4;ax1]", "shape",
            e => ProjectMany(e, e.TensorUnstack(unstack.F(), 1)),
            e => ProjectMany(e, e.TensorUnstack(unstack.D(), 1)),
            ParityTol.Exact, opMethod: "TensorUnstack", gpuMinimumKernelLaunches: 2);

        var broadcastA = OpInput.Rand(6095, new[] { 2, 1, 3 });
        var broadcastB = OpInput.Rand(6096, new[] { 1, 4, 1 });
        yield return new OpCase("TensorBroadcastTensors[2,1,3;1,4,1]", "shape",
            e => ProjectMany(e, e.TensorBroadcastTensors(new[] { broadcastA.F(), broadcastB.F() })),
            e => ProjectMany(e, e.TensorBroadcastTensors(new[] { broadcastA.D(), broadcastB.D() })),
            ParityTol.Exact, opMethod: "TensorBroadcastTensors", gpuMinimumKernelLaunches: 2);

        var gridX = OpInput.From(new[] { -1.0, 0.0, 2.0 }, new[] { 3 });
        var gridY = OpInput.From(new[] { 10.0, 20.0, 30.0, 40.0 }, new[] { 4 });
        yield return new OpCase("TensorMeshgrid[3;4;xy]", "shape",
            e => ProjectMany(e, e.TensorMeshgrid(new[] { gridX.F(), gridY.F() }, "xy")),
            e => ProjectMany(e, e.TensorMeshgrid(new[] { gridX.D(), gridY.D() }, "xy")),
            ParityTol.Exact, opMethod: "TensorMeshgrid", gpuMinimumKernelLaunches: 2);
    }

    private static Tensor<T> ProjectMany<T>(IEngine engine, Tensor<T>[] values)
    {
        if (values.Length == 0)
            return new Tensor<T>(new[] { 0 });

        var flattened = new Tensor<T>[values.Length];
        try
        {
            for (int i = 0; i < values.Length; i++)
                flattened[i] = engine.Reshape(values[i], new[] { values[i].Length });
            return engine.TensorConcatenate(flattened, 0);
        }
        finally
        {
            for (int i = 0; i < flattened.Length; i++) flattened[i]?.Dispose();
            for (int i = 0; i < values.Length; i++) values[i]?.Dispose();
        }
    }

    public static IEnumerable<OpCase> NativeComplexPending()
    {
        var realA = OpInput.Rand(6080, new[] { 2, 8 });
        var imaginaryA = OpInput.Rand(6081, new[] { 2, 8 });
        var realB = OpInput.Rand(6082, new[] { 2, 8 });
        var imaginaryB = OpInput.Rand(6083, new[] { 2, 8 });

        yield return new OpCase("NativeComplexAdd[2,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexAdd(realA.CF(imaginaryA), realB.CF(imaginaryB))),
            e => ProjectComplex(e, e.NativeComplexAdd(realA.CD(imaginaryA), realB.CD(imaginaryB))),
            ParityTol.Accum(2e-3), opMethod: "NativeComplexAdd");
        yield return new OpCase("NativeComplexConjugate[2,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexConjugate(realA.CF(imaginaryA))),
            e => ProjectComplex(e, e.NativeComplexConjugate(realA.CD(imaginaryA))),
            ParityTol.Accum(2e-3), opMethod: "NativeComplexConjugate");
        yield return new OpCase("NativeComplexMultiply[2,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexMultiply(realA.CF(imaginaryA), realB.CF(imaginaryB))),
            e => ProjectComplex(e, e.NativeComplexMultiply(realA.CD(imaginaryA), realB.CD(imaginaryB))),
            ParityTol.Accum(2e-3), opMethod: "NativeComplexMultiply");
        yield return new OpCase("NativeComplexCrossSpectral[2,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexCrossSpectral(realA.CF(imaginaryA), realB.CF(imaginaryB))),
            e => ProjectComplex(e, e.NativeComplexCrossSpectral(realA.CD(imaginaryA), realB.CD(imaginaryB))),
            ParityTol.Accum(2e-3), opMethod: "NativeComplexCrossSpectral");
        yield return new OpCase("NativeComplexScale[2,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexScale(realA.CF(imaginaryA), 0.375f)),
            e => ProjectComplex(e, e.NativeComplexScale(realA.CD(imaginaryA), 0.375)),
            ParityTol.Accum(2e-3), opMethod: "NativeComplexScale");

        var magnitudes = OpInput.RandPositive(6084, new[] { 2, 8 }, 0.2, 2.0);
        var phases = OpInput.Rand(6085, new[] { 2, 8 }, -2.5, 2.5);
        yield return new OpCase("NativeComplexFromPolar[2,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexFromPolar(magnitudes.F(), phases.F())),
            e => ProjectComplex(e, e.NativeComplexFromPolar(magnitudes.D(), phases.D())),
            ParityTol.Accum(2e-3), opMethod: "NativeComplexFromPolar",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("NativeComplexTopK[2,8;k5]", "complex",
            e => ProjectComplex(e, e.NativeComplexTopK(realA.CF(imaginaryA), 5)),
            e => ProjectComplex(e, e.NativeComplexTopK(realA.CD(imaginaryA), 5)),
            ParityTol.Accum(2e-3), opMethod: "NativeComplexTopK");

        yield return new OpCase("NativeComplexFFT[2,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexFFT(realA.F())),
            e => ProjectComplex(e, e.NativeComplexFFT(realA.D())),
            ParityTol.Accum(4e-3), opMethod: "NativeComplexFFT",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        yield return new OpCase("NativeComplexFFTComplex[2,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexFFTComplex(realA.CF(imaginaryA))),
            e => ProjectComplex(e, e.NativeComplexFFTComplex(realA.CD(imaginaryA))),
            ParityTol.Accum(4e-3), opMethod: "NativeComplexFFTComplex");
        yield return new OpCase("NativeComplexIFFT[2,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexIFFT(realA.CF(imaginaryA))),
            e => ProjectComplex(e, e.NativeComplexIFFT(realA.CD(imaginaryA))),
            ParityTol.Accum(4e-3), opMethod: "NativeComplexIFFT");

        var real2D = OpInput.Rand(6090, new[] { 2, 4, 8 });
        yield return new OpCase("NativeComplexFFT2D[2,4,8]", "complex",
            e => ProjectComplex(e, e.NativeComplexFFT2D(real2D.F())),
            e => ProjectComplex(e, e.NativeComplexFFT2D(real2D.D())),
            ParityTol.Accum(5e-3), opMethod: "NativeComplexFFT2D",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);
        var realND = OpInput.Rand(6091, new[] { 4, 3, 8 });
        yield return new OpCase("NativeComplexFFTND[4,3,8;axes0,2]", "complex",
            e => ProjectComplex(e, e.NativeComplexFFTND(realND.F(), new[] { 0, 2 })),
            e => ProjectComplex(e, e.NativeComplexFFTND(realND.D(), new[] { 0, 2 })),
            ParityTol.Accum(5e-3), opMethod: "NativeComplexFFTND",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var waveform = OpInput.Rand(6092, new[] { 2, 16 });
        yield return new OpCase("NativeAnalyticSignal[2,16;2-6Hz]", "complex",
            e => ProjectComplex(e, e.NativeAnalyticSignal(waveform.F(), 2.0, 6.0, 32.0)),
            e => ProjectComplex(e, e.NativeAnalyticSignal(waveform.D(), 2.0, 6.0, 32.0)),
            ParityTol.Accum(4e-3), opMethod: "NativeAnalyticSignal",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        var spectrumReal = OpInput.Rand(6093, new[] { 16 });
        var spectrumImaginary = OpInput.Rand(6094, new[] { 16 });
        yield return new OpCase("NativeBispectrum[16;4,4]", "complex",
            e => ProjectComplex(e, e.NativeBispectrum(spectrumReal.CF(spectrumImaginary), 4, 4)),
            e => ProjectComplex(e, e.NativeBispectrum(spectrumReal.CD(spectrumImaginary), 4, 4)),
            ParityTol.Accum(3e-3), opMethod: "NativeBispectrum");
        yield return new OpCase("NativeTrispectrum[16;3,3,3]", "complex",
            e => ProjectComplex(e, e.NativeTrispectrum(spectrumReal.CF(spectrumImaginary), 3, 3, 3)),
            e => ProjectComplex(e, e.NativeTrispectrum(spectrumReal.CD(spectrumImaginary), 3, 3, 3)),
            ParityTol.Accum(4e-3), opMethod: "NativeTrispectrum");
    }

    private static Tensor<T> ProjectComplex<T>(IEngine engine, Tensor<Complex<T>> value)
    {
        using (value)
        using (var magnitude = engine.NativeComplexMagnitude(value))
        using (var phase = engine.NativeComplexPhase(value))
            return engine.TensorConcatenate(new[] { magnitude, phase }, 0);
    }

    // The model-level ops of CpuEngine.TorchModelOps: the eight activations, fake quantization, top-k softmax and the
    // time embedding run TorchModelOpsKernels on the device; the CRF log-partition runs its per-step recursion kernels;
    // log-softmin, the hyperbolic linear layer and the soft tree / instance-based learners compose device ops.
    public static IEnumerable<OpCase> TorchModelOps()
    {
        var x = OpInput.Rand(7000, new[] { 4, 16 }, -4.0, 4.0);
        yield return new OpCase("TensorLisht[4,16]", "activation", e => e.TensorLisht(x.F()), e => e.TensorLisht(x.D()),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorLisht");
        yield return new OpCase("TensorBentIdentity[4,16]", "activation", e => e.TensorBentIdentity(x.F()), e => e.TensorBentIdentity(x.D()),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorBentIdentity");
        yield return new OpCase("TensorGaussian[4,16]", "activation", e => e.TensorGaussian(x.F()), e => e.TensorGaussian(x.D()),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorGaussian");
        yield return new OpCase("TensorScaledTanh[4,16;a1.7,b0.6]", "activation", e => e.TensorScaledTanh(x.F(), 1.7, 0.6),
            e => e.TensorScaledTanh(x.D(), 1.7, 0.6), ParityTol.Ulp(16, 1e-6), opMethod: "TensorScaledTanh");
        yield return new OpCase("TensorThresholdedRelu[4,16;t0.5]", "activation", e => e.TensorThresholdedRelu(x.F(), 0.5),
            e => e.TensorThresholdedRelu(x.D(), 0.5), ParityTol.Exact, opMethod: "TensorThresholdedRelu");
        yield return new OpCase("TensorIsru[4,16;a0.8]", "activation", e => e.TensorIsru(x.F(), 0.8), e => e.TensorIsru(x.D(), 0.8),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorIsru");
        yield return new OpCase("TensorSqrbf[4,16;b1.3]", "activation", e => e.TensorSqrbf(x.F(), 1.3), e => e.TensorSqrbf(x.D(), 1.3),
            ParityTol.Ulp(16, 1e-6), opMethod: "TensorSqrbf");
        yield return new OpCase("TensorSurrogateSpike[4,16;t0.3,b4]", "activation", e => e.TensorSurrogateSpike(x.F(), 0.3, 4.0),
            e => e.TensorSurrogateSpike(x.D(), 0.3, 4.0), ParityTol.Exact, opMethod: "TensorSurrogateSpike");
        yield return new OpCase("TensorLogSoftmin[4,16;-1]", "activation", e => e.TensorLogSoftmin(x.F()), e => e.TensorLogSoftmin(x.D()),
            ParityTol.Accum(1e-5), opMethod: "TensorLogSoftmin");
        // A non-last axis: the compiled plans' pinned row kernel once replayed it as the last axis.
        yield return new OpCase("TensorLogSoftmin[4,16;0]", "activation", e => e.TensorLogSoftmin(x.F(), 0), e => e.TensorLogSoftmin(x.D(), 0),
            ParityTol.Accum(1e-5), opMethod: "TensorLogSoftmin");
        yield return new OpCase("TensorLogSoftmax[4,16;0]", "activation", e => e.TensorLogSoftmax(x.F(), 0), e => e.TensorLogSoftmax(x.D(), 0),
            ParityTol.Accum(1e-5), opMethod: "TensorLogSoftmax");

        var q = OpInput.Rand(7001, new[] { 4, 33 }, -3.0, 3.0);
        yield return new OpCase("TensorFakeQuantize[4,33;8b]", "quantization", e => e.TensorFakeQuantize(q.F()), e => e.TensorFakeQuantize(q.D()),
            ParityTol.Ulp(4, 1e-6), opMethod: "TensorFakeQuantize");
        yield return new OpCase("TensorFakeQuantize[4,33;4b,asym]", "quantization", e => e.TensorFakeQuantize(q.F(), 4, null, null, symmetric: false),
            e => e.TensorFakeQuantize(q.D(), 4, null, null, symmetric: false), ParityTol.Ulp(4, 1e-6), opMethod: "TensorFakeQuantize");
        yield return new OpCase("TensorFakeQuantize[4,33;3b,s0.25,z1]", "quantization", e => e.TensorFakeQuantize(q.F(), 3, 0.25, 1, symmetric: false),
            e => e.TensorFakeQuantize(q.D(), 3, 0.25, 1, symmetric: false), ParityTol.Ulp(4, 1e-6), opMethod: "TensorFakeQuantize");

        var scores = OpInput.Rand(7002, new[] { 4, 16 }, -3.0, 3.0);
        yield return new OpCase("TensorTopKSoftmax[4,16;k3]", "activation", e => e.TensorTopKSoftmax(scores.F(), 3),
            e => e.TensorTopKSoftmax(scores.D(), 3), ParityTol.Ulp(16, 1e-6), opMethod: "TensorTopKSoftmax");
        // A vocabulary-sized row: the device's chunk-selection path.
        var vocab = OpInput.Rand(7019, new[] { 2, 50000 }, -6.0, 6.0);
        yield return new OpCase("TensorTopKSoftmax[2,50000;k8]", "activation", e => e.TensorTopKSoftmax(vocab.F(), 8),
            e => e.TensorTopKSoftmax(vocab.D(), 8), ParityTol.Ulp(16, 1e-6), opMethod: "TensorTopKSoftmax");
        var longCrf = OpInput.Rand(7020, new[] { 2, 300, 5 }, -2.0, 2.0);
        var longCrfTransitions = OpInput.Rand(7021, new[] { 5, 5 });
        yield return new OpCase("TensorCrfForward[2,300,5]", "sequence", e => e.TensorCrfForward(longCrf.F(), longCrfTransitions.F()),
            e => e.TensorCrfForward(longCrf.D(), longCrfTransitions.D()), ParityTol.Accum(1e-4), opMethod: "TensorCrfForward");

        var timesteps = OpInput.From(new[] { 0.0, 1.0, 7.0, 49.5, 250.0, 999.0 }, new[] { 6 });
        yield return new OpCase("TensorSinusoidalTimeEmbedding[6;d32]", "embedding", e => e.TensorSinusoidalTimeEmbedding(timesteps.F(), 32),
            e => e.TensorSinusoidalTimeEmbedding(timesteps.D(), 32), ParityTol.Ulp(16, 2e-6), opMethod: "TensorSinusoidalTimeEmbedding");

        var emissions = OpInput.Rand(7003, new[] { 2, 5, 4 }, -2.0, 2.0);
        var transitions = OpInput.Rand(7004, new[] { 4, 4 });
        var startScores = OpInput.Rand(7005, new[] { 4 });
        var endScores = OpInput.Rand(7006, new[] { 4 });
        yield return new OpCase("TensorCrfForward[2,5,4;start,end]", "sequence",
            e => e.TensorCrfForward(emissions.F(), transitions.F(), startScores.F(), endScores.F()),
            e => e.TensorCrfForward(emissions.D(), transitions.D(), startScores.D(), endScores.D()), ParityTol.Accum(1e-5),
            opMethod: "TensorCrfForward");
        var emissions2 = OpInput.Rand(7007, new[] { 6, 3 }, -2.0, 2.0);
        var transitions2 = OpInput.Rand(7008, new[] { 3, 3 });
        yield return new OpCase("TensorCrfForward[6,3]", "sequence", e => e.TensorCrfForward(emissions2.F(), transitions2.F()),
            e => e.TensorCrfForward(emissions2.D(), transitions2.D()), ParityTol.Accum(1e-5), opMethod: "TensorCrfForward");

        var hx = OpInput.Rand(7009, new[] { 5, 6 }, -0.3, 0.3);
        var hw = OpInput.Rand(7010, new[] { 4, 6 }, -0.5, 0.5);
        var hb = OpInput.Rand(7011, new[] { 4 }, -0.2, 0.2);
        yield return new OpCase("TensorHyperbolicLinear[5,6->4;c0.8]", "hyperbolic",
            e => e.TensorHyperbolicLinear(hx.F(), hw.F(), hb.F(), 0.8), e => e.TensorHyperbolicLinear(hx.D(), hw.D(), hb.D(), 0.8),
            ParityTol.Accum(1e-4), opMethod: "TensorHyperbolicLinear");

        var splitInput = OpInput.Rand(7012, new[] { 5 });
        var left = OpInput.Rand(7013, new[] { 3, 2 });
        var right = OpInput.Rand(7014, new[] { 3, 2 });
        yield return new OpCase("TensorSoftSplit[5;3,2;f2]", "tree",
            e => e.TensorSoftSplit(splitInput.F(), left.F(), right.F(), 2, 0.1, 0.7),
            e => e.TensorSoftSplit(splitInput.D(), left.D(), right.D(), 2, 0.1, 0.7), ParityTol.Accum(1e-5), opMethod: "TensorSoftSplit");

        var queries = OpInput.Rand(7015, new[] { 3, 4 });
        var support = OpInput.Rand(7016, new[] { 6, 4 });
        var labels = OpInput.Rand(7017, new[] { 6, 2 });
        yield return new OpCase("TensorSoftKnn[3,4;6;t0.9]", "instance",
            e => e.TensorSoftKnn(queries.F(), support.F(), labels.F(), 0.9),
            e => e.TensorSoftKnn(queries.D(), support.D(), labels.D(), 0.9), ParityTol.Accum(1e-4), opMethod: "TensorSoftKnn");
        var lwrLabels = OpInput.Rand(7018, new[] { 6 });
        yield return new OpCase("TensorSoftLocallyWeighted[3,4;6;h1.5]", "instance",
            e => e.TensorSoftLocallyWeighted(queries.F(), support.F(), lwrLabels.F(), 1.5),
            e => e.TensorSoftLocallyWeighted(queries.D(), support.D(), lwrLabels.D(), 1.5), ParityTol.Accum(1e-4),
            opMethod: "TensorSoftLocallyWeighted");
    }

    public static IEnumerable<OpCase> DeterministicPendingAudio()
    {
        const int nFft = 16;
        const int hopLength = 4;
        var window = OpInput.From(Enumerable.Range(0, nFft)
            .Select(i => 0.5 - 0.5 * System.Math.Cos(2.0 * System.Math.PI * i / nFft))
            .ToArray(), new[] { nFft });
        var magnitude = OpInput.RandPositive(6040, new[] { 2, 9, 9 }, 0.05, 2.0);
        var phase = OpInput.Rand(6041, new[] { 2, 9, 9 }, -System.Math.PI, System.Math.PI);
        yield return new OpCase("ISTFT[2,9,9;n16;h4]", "audio",
            e => e.ISTFT(magnitude.F(), phase.F(), nFft, hopLength, window.F(), center: true),
            e => e.ISTFT(magnitude.D(), phase.D(), nFft, hopLength, window.D(), center: true),
            ParityTol.Accum(1e-3), opMethod: "ISTFT");

        var griffinMagnitude = OpInput.RandPositive(6050, new[] { 5, 17 }, 0.05, 2.0);
        var griffinWindow = OpInput.From(Enumerable.Range(0, 8)
            .Select(i => 0.5 - 0.5 * System.Math.Cos(2.0 * System.Math.PI * i / 8.0))
            .ToArray(), new[] { 8 });
        yield return new OpCase("GriffinLim[5,17;n8;2iter]", "audio",
            e => e.GriffinLim(griffinMagnitude.F(), 8, 2, griffinWindow.F(), 2, 0.5),
            e => e.GriffinLim(griffinMagnitude.D(), 8, 2, griffinWindow.D(), 2, 0.5),
            ParityTol.Accum(5e-3), opMethod: "GriffinLim");

        var stretchWaveform = OpInput.Rand(6060, new[] { 128 });
        yield return new OpCase("TimeStretch[128;r1.5;n16]", "audio",
            e => e.TimeStretch(stretchWaveform.F(), 1.5, nFft, hopLength),
            e => e.TimeStretch(stretchWaveform.D(), 1.5, nFft, hopLength),
            ParityTol.Accum(3e-3), opMethod: "TimeStretch");

        // The two stages of PitchShift(3 semitones) at its own parameters: a sub-1 stretch rate and a non-integer
        // resample ratio. Rate 1.5 and a 2:1 resample (the cases above) do not exercise either.
        var pitchStageWaveform = OpInput.Rand(6062, new[] { 256 });
        double pitchRate = 1.0 / System.Math.Pow(2.0, 3.0 / 12.0);
        yield return new OpCase("TimeStretch[256;r0.84;n16]", "audio",
            e => e.TimeStretch(pitchStageWaveform.F(), pitchRate, nFft, hopLength),
            e => e.TimeStretch(pitchStageWaveform.D(), pitchRate, nFft, hopLength),
            ParityTol.Accum(3e-3), opMethod: "TimeStretch");
        var resampleStageWaveform = OpInput.Rand(6063, new[] { 304 });
        yield return new OpCase("Resample[304;19027->16000]", "audio",
            e => e.Resample(resampleStageWaveform.F(), 19027, 16000),
            e => e.Resample(resampleStageWaveform.D(), 19027, 16000),
            ParityTol.Accum(1e-3), opMethod: "Resample");

        var pitchWaveform = OpInput.Rand(6061, new[] { 256 });
        yield return new OpCase("PitchShift[256;3st;n16]", "audio",
            e => e.PitchShift(pitchWaveform.F(), 16000, 3.0, nFft, hopLength),
            e => e.PitchShift(pitchWaveform.D(), 16000, 3.0, nFft, hopLength),
            ParityTol.Accum(5e-3), opMethod: "PitchShift");

        var cavityInput = OpInput.Rand(6070, new[] { 2, 16 });
        var cavityFilterReal = OpInput.Rand(6071, new[] { 3, 16 });
        var cavityFilterImaginary = OpInput.Rand(6072, new[] { 3, 16 });
        yield return new OpCase("NativeBatchedCavityForward[2,16;3c;2b]", "audio",
            e => e.NativeBatchedCavityForward(
                cavityInput.F(), cavityFilterReal.CF(cavityFilterImaginary), 2),
            e => e.NativeBatchedCavityForward(
                cavityInput.D(), cavityFilterReal.CD(cavityFilterImaginary), 2),
            ParityTol.Accum(3e-3), opMethod: "NativeBatchedCavityForward")
        { GraphCaptureExpectation = GraphCaptureExpectation.HeterogeneousInput };
    }

    // Previously unregistered resident layout, embedding, and hash-grid backward paths.
    public static IEnumerable<OpCase> ResidentLayoutEmbeddingHashBackward()
    {
        var layoutInput = OpInput.Rand(6000, new[] { 1, 8, 2, 3 });
        yield return new OpCase("ReorderToNchwc[1,8,2,3;c8]", "shape",
            e => e.ReorderToNchwc(layoutInput.F(), TensorLayout.Nchwc8),
            e => e.ReorderToNchwc(layoutInput.D(), TensorLayout.Nchwc8),
            ParityTol.Exact, opMethod: "ReorderToNchwc");

        var embeddings = OpInput.Rand(6010, new[] { 6, 4 });
        var indices = new Tensor<int>(new[] { 4, 1, 4, 0 }, new[] { 2, 2 });
        yield return new OpCase("TensorEmbeddingLookup[6,4;2,2]", "index",
            e => e.TensorEmbeddingLookup(embeddings.F(), indices),
            e => e.TensorEmbeddingLookup(embeddings.D(), indices),
            ParityTol.Exact, opMethod: "TensorEmbeddingLookup",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.MixedElementTypes);

        var embeddingGrad = OpInput.Rand(6011, new[] { 2, 2, 4 });
        yield return new OpCase("TensorEmbeddingLookupBackward[2,2,4;v6]", "index",
            e => e.TensorEmbeddingLookupBackward(embeddingGrad.F(), indices, 6, 4),
            e => e.TensorEmbeddingLookupBackward(embeddingGrad.D(), indices, 6, 4),
            ParityTol.Accum(1e-6), opMethod: "TensorEmbeddingLookupBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.MixedElementTypes);

        var positions = OpInput.Rand(6020, new[] { 5, 3 }, 0.0, 1.0);
        var table0 = OpInput.Rand(6021, new[] { 16, 2 });
        var table1 = OpInput.Rand(6022, new[] { 16, 2 });
        var outputGradient = OpInput.Rand(6023, new[] { 5, 4 });
        yield return new OpCase("MultiresolutionHashEncodingBackward[5,3;2lvl;t0]", "encoding",
            e => FirstHashGradient(e.MultiresolutionHashEncodingBackward(
                positions.F(), new[] { table0.F(), table1.F() }, 4, 2.0, 2, outputGradient.F())),
            e => FirstHashGradient(e.MultiresolutionHashEncodingBackward(
                positions.D(), new[] { table0.D(), table1.D() }, 4, 2.0, 2, outputGradient.D())),
            ParityTol.Accum(1e-3), opMethod: "MultiresolutionHashEncodingBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        var pacWaveforms = OpInput.Rand(6030, new[] { 2, 32 });
        var gammaBands = new[] { (12.0, 18.0), (18.0, 26.0) };
        yield return new OpCase("NativePacFeatures[2,32;2bands]", "audio",
            e => e.NativePacFeatures(pacWaveforms.F(), 64, 32, 4.0, 8.0, gammaBands),
            e => e.NativePacFeatures(pacWaveforms.D(), 64, 32, 4.0, 8.0, gammaBands),
            ParityTol.Accum(2e-3), opMethod: "NativePacFeatures");

        var paddedPacWaveforms = OpInput.Rand(6031, new[] { 2, 30 });
        yield return new OpCase("NativePacFeatures[2,30->32;2bands]", "audio",
            e => e.NativePacFeatures(paddedPacWaveforms.F(), 64, 32, 4.0, 8.0, gammaBands),
            e => e.NativePacFeatures(paddedPacWaveforms.D(), 64, 32, 4.0, 8.0, gammaBands),
            ParityTol.Accum(2e-3), opMethod: "NativePacFeatures");
    }

    private static Tensor<T> FirstHashGradient<T>(Tensor<T>[] gradients)
    {
        for (int i = 1; i < gradients.Length; i++) gradients[i].Dispose();
        return gradients[0];
    }

    // Inverse real FFT (interleaved-complex input -> real signal).
    public static IEnumerable<OpCase> IrfftBatch()
    {
        // outputLength 8 -> numFreqs 5 -> interleaved input last dim = 10.
        var irIn = OpInput.Rand(5900, new[] { 10 });
        yield return new OpCase("IRFFT[10->8]", "complex",
            e => e.IRFFT(irIn.F(), 8), e => e.IRFFT(irIn.D(), 8),
            ParityTol.Accum(1e-3), opMethod: "IRFFT")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
    }

    // Masked select / scatter with a fixed Bit mask.
    public static IEnumerable<OpCase> MaskedSelectScatter()
    {
        var bits = new Bit[24];
        for (int i = 0; i < 24; i++) bits[i] = (i % 2) == 0;
        var t = OpInput.Rand(5800, new[] { 4, 6 });
        yield return new OpCase("TensorMaskedSelect[4,6;checker]", "index",
            e => e.TensorMaskedSelect(t.F(), new Tensor<Bit>((Bit[])bits.Clone(), new[] { 4, 6 })),
            e => e.TensorMaskedSelect(t.D(), new Tensor<Bit>((Bit[])bits.Clone(), new[] { 4, 6 })),
            ParityTol.Exact, opMethod: "TensorMaskedSelect")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.DataDependentOutputShape,
            GraphCaptureSignatureConstraint = GraphCaptureSignatureConstraint.HeterogeneousInput
        };

        var src = OpInput.Rand(5801, new[] { 12 });
        yield return new OpCase("TensorMaskedScatter[4,6;checker]", "index",
            e => e.TensorMaskedScatter(t.F(), new Tensor<Bit>((Bit[])bits.Clone(), new[] { 4, 6 }), src.F()),
            e => e.TensorMaskedScatter(t.D(), new Tensor<Bit>((Bit[])bits.Clone(), new[] { 4, 6 }), src.D()),
            ParityTol.Exact, opMethod: "TensorMaskedScatter",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    // Complex conjugate (interleaved), reorder-to-NCHWc, N-D IFFT-real.
    public static IEnumerable<OpCase> ConjReorderNdIfft()
    {
        var ca = OpInput.Rand(5700, new[] { 4, 6 });
        yield return new OpCase("TensorComplexConjugate[4,6]", "complex",
            e => e.TensorComplexConjugate(ca.F()), e => e.TensorComplexConjugate(ca.D()),
            ParityTol.Exact, opMethod: "TensorComplexConjugate");

        // FOUND (quarantined): GPU N-D IFFT-to-real diverges ~0.32 abs (CPU 20 ULP vs oracle) —
        // same GPU FFT-kernel family as the 2D IFFT / spectral filters.
        var re2 = OpInput.Rand(5720, new[] { 4, 4 });
        var im2 = OpInput.Rand(5721, new[] { 4, 4 });
        yield return new OpCase("NativeComplexIFFTNDReal[4,4]", "complex",
            e => e.NativeComplexIFFTNDReal(re2.CF(im2), new[] { 0, 1 }),
            e => e.NativeComplexIFFTNDReal(re2.CD(im2), new[] { 0, 1 }),
            ParityTol.Accum(1e-3), opMethod: "NativeComplexIFFTNDReal",
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    // Grouped-deform mask backward, fold, reorder-to-NCHW, unique-consecutive.
    public static IEnumerable<OpCase> FoldReorderUnique()
    {
        var gin = OpInput.Rand(5600, new[] { 1, 4, 8, 8 });
        var gk = OpInput.Rand(5601, new[] { 4, 2, 3, 3 });
        var goff = OpInput.Rand(5602, new[] { 1, 18, 8, 8 }, -1, 1);
        var gmask = OpInput.Rand(5603, new[] { 1, 9, 8, 8 }, 0.0, 1.0);
        var ggo = OpInput.Rand(5604, new[] { 1, 4, 8, 8 });
        var s = new[] { 1, 1 };
        yield return new OpCase("DeformableConv2DGroupedBackwardMask[1,4,8,8;g2]", "conv",
            e => e.DeformableConv2DGroupedBackwardMask(ggo.F(), gin.F(), gk.F(), goff.F(), gmask.F(), s, s, s, 2, 1),
            e => e.DeformableConv2DGroupedBackwardMask(ggo.D(), gin.D(), gk.D(), goff.D(), gmask.D(), s, s, s, 2, 1),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2DGroupedBackwardMask", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Fold: unfolded columns [1, C*kh*kw=8, L=4] -> [1,2,4,4] (kernel 2x2 stride 2).
        var foldIn = OpInput.Rand(5610, new[] { 1, 8, 4 });
        // FIXED (#775): GPU Fold read the channel count from outputSize[0] (the spatial height) instead
        // of input-dim-1 / (kH*kW), producing a [B, outH, outH, outW] output. Channels now derived correctly.
        yield return new OpCase("Fold[1,8,4->4,4]", "shape",
            e => e.Fold(foldIn.F(), new[] { 4, 4 }, new[] { 2, 2 }, new[] { 2, 2 }, new[] { 0, 0 }),
            e => e.Fold(foldIn.D(), new[] { 4, 4 }, new[] { 2, 2 }, new[] { 2, 2 }, new[] { 0, 0 }),
            ParityTol.Ulp(4), opMethod: "Fold");

        // Reorder to NCHW. Distinct dims (2,3,4,5) so a wrong axis permutation is observable rather
        // than hidden by a square/symmetric shape.
        var reIn = OpInput.Rand(5620, new[] { 2, 3, 4, 5 });
        yield return new OpCase("ReorderToNchw[2,3,4,5]", "shape",
            e => e.ReorderToNchw(reIn.F()), e => e.ReorderToNchw(reIn.D()),
            ParityTol.Exact, opMethod: "ReorderToNchw") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };

        // Unique-consecutive: consecutive duplicates ARE collapsed while non-consecutive repeats are
        // kept, so the deterministic input [1,1,2,2,2,3,3,1] must reduce to [1,2,3,1] (not an identity).
        var uc = OpInput.From(new double[] { 1, 1, 2, 2, 2, 3, 3, 1 }, new[] { 8 });
        yield return new OpCase("TensorUniqueConsecutive[8;dupes]", "index",
            e => e.TensorUniqueConsecutive(uc.F()), e => e.TensorUniqueConsecutive(uc.D()),
            ParityTol.Exact, opMethod: "TensorUniqueConsecutive")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.DataDependentOutputShape,
            GpuReadbackContract = GpuReadbackContract.DynamicResultShape
        };
    }

    // MaxPool 2D/3D backward (indices from WithIndices) + pitch shift.
    public static IEnumerable<OpCase> MaxPoolBwdAudio()
    {
        // 2D: input [1,2,8,8], pool/stride [2,2] -> pooled [1,2,4,4].
        var in2 = OpInput.Rand(5500, new[] { 1, 2, 8, 8 });
        var go2 = OpInput.Rand(5501, new[] { 1, 2, 4, 4 });
        var setupCpu = new CpuEngine();
        setupCpu.MaxPool2DWithIndices(in2.F(), new[] { 2, 2 }, new[] { 2, 2 }, out var idx2F).Dispose();
        setupCpu.MaxPool2DWithIndices(in2.D(), new[] { 2, 2 }, new[] { 2, 2 }, out var idx2D).Dispose();
        yield return new OpCase("MaxPool2DBackward[1,2,8,8]", "pool",
            e => e.MaxPool2DBackward(go2.F(), idx2F, new[] { 1, 2, 8, 8 }, new[] { 2, 2 }, new[] { 2, 2 }),
            e => e.MaxPool2DBackward(go2.D(), idx2D, new[] { 1, 2, 8, 8 }, new[] { 2, 2 }, new[] { 2, 2 }),
            ParityTol.Exact, opMethod: "MaxPool2DBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("MaxPool2DBackwardWithTensorIndices[1,2,8,8]", "pool",
            e => { e.MaxPool2DWithTensorIndices(in2.F(), new[] { 2, 2 }, new[] { 2, 2 }, out var idx); return e.MaxPool2DBackwardWithTensorIndices(go2.F(), idx, new[] { 1, 2, 8, 8 }, new[] { 2, 2 }, new[] { 2, 2 }); },
            e => { e.MaxPool2DWithTensorIndices(in2.D(), new[] { 2, 2 }, new[] { 2, 2 }, out var idx); return e.MaxPool2DBackwardWithTensorIndices(go2.D(), idx, new[] { 1, 2, 8, 8 }, new[] { 2, 2 }, new[] { 2, 2 }); },
            ParityTol.Exact, opMethod: "MaxPool2DBackwardWithTensorIndices", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // 3D: input [1,2,4,4,4], pool/stride [2,2,2] -> pooled [1,2,2,2,2].
        var in3 = OpInput.Rand(5510, new[] { 1, 2, 4, 4, 4 });
        var go3 = OpInput.Rand(5511, new[] { 1, 2, 2, 2, 2 });
        setupCpu.MaxPool3DWithIndices(in3.F(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out var idx3F).Dispose();
        setupCpu.MaxPool3DWithIndices(in3.D(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out var idx3D).Dispose();
        yield return new OpCase("MaxPool3DBackward[1,2,4,4,4]", "pool",
            e => e.MaxPool3DBackward(go3.F(), idx3F, new[] { 1, 2, 4, 4, 4 }, new[] { 2, 2, 2 }, new[] { 2, 2, 2 }),
            e => e.MaxPool3DBackward(go3.D(), idx3D, new[] { 1, 2, 4, 4, 4 }, new[] { 2, 2, 2 }, new[] { 2, 2, 2 }),
            ParityTol.Exact, opMethod: "MaxPool3DBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("MaxPool3DBackwardWithTensorIndices[1,2,4,4,4]", "pool",
            e => { e.MaxPool3DWithTensorIndices(in3.F(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out var idx); return e.MaxPool3DBackwardWithTensorIndices(go3.F(), idx, new[] { 1, 2, 4, 4, 4 }, new[] { 2, 2, 2 }, new[] { 2, 2, 2 }); },
            e => { e.MaxPool3DWithTensorIndices(in3.D(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out var idx); return e.MaxPool3DBackwardWithTensorIndices(go3.D(), idx, new[] { 1, 2, 4, 4, 4 }, new[] { 2, 2, 2 }, new[] { 2, 2, 2 }); },
            ParityTol.Exact, opMethod: "MaxPool3DBackwardWithTensorIndices", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    // SH backward, CTC loss, batched spectral filter.
    public static IEnumerable<OpCase> ShBwdCtcSpectralBatch()
    {
        var shC = OpInput.Rand(5400, new[] { 4, 9, 3 });
        var viewDir = OpInput.Rand(5401, new[] { 4, 3 }, -1, 1);
        var shGo = OpInput.Rand(5402, new[] { 4, 3 });
        yield return new OpCase("EvaluateSphericalHarmonicsBackward[4,9,3;deg2]", "geometry",
            e => e.EvaluateSphericalHarmonicsBackward(shC.F(), viewDir.F(), 2, shGo.F()),
            e => e.EvaluateSphericalHarmonicsBackward(shC.D(), viewDir.D(), 2, shGo.D()),
            ParityTol.Accum(1e-3), opMethod: "EvaluateSphericalHarmonicsBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // CTC loss: logProbs [T=4, N=2, C=5] (log-softmaxed), targets flat, lengths per batch.
        var lp = OpInput.Rand(5410, new[] { 4, 2, 5 });
        var targets = new Tensor<int>(new[] { 1, 2, 3, 4 }, new[] { 4 });
        yield return new OpCase("TensorCTCLoss[T4,N2,C5]", "loss",
            e => e.TensorCTCLoss(e.TensorLogSoftmax(lp.F(), -1), targets, new[] { 4, 4 }, new[] { 2, 2 }, 0),
            e => e.TensorCTCLoss(e.TensorLogSoftmax(lp.D(), -1), targets, new[] { 4, 4 }, new[] { 2, 2 }, 0),
            ParityTol.Accum(1e-3), opMethod: "TensorCTCLoss",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // The CTC lattice itself: log-alpha and log-beta [N, T, 2U+1] (both T-typed, the integer targets an input).
        // Unreachable lattice cells are -inf, so both outputs are compared as probabilities, exp(log) in [0, 1].
        // Both lattice ops take log-probabilities as given and are not recorded for autograd (like aten._ctc_loss's
        // log_alpha), so the inputs are log-softmaxed here on the host rather than through a recorded engine op.
        var latticeLp = OpInput.From(CtcLogSoftmaxRows(5 * 2, 4), new[] { 5, 2, 4 });
        var latticeTargets = new Tensor<int>(new[] { 1, 2, 3, 3 }, new[] { 4 });
        yield return HomogeneousOutputCase("TensorCTCForwardBackward[T5,N2,C4][all-outputs]", "loss",
            "TensorCTCForwardBackward",
            e =>
            {
                var (alpha, beta) = e.TensorCTCForwardBackward(latticeLp.F(), latticeTargets,
                    new[] { 5, 4 }, new[] { 2, 2 }, 0);
                return new[] { e.TensorExp(alpha), e.TensorExp(beta) };
            },
            e =>
            {
                var (alpha, beta) = e.TensorCTCForwardBackward(latticeLp.D(), latticeTargets,
                    new[] { 5, 4 }, new[] { 2, 2 }, 0);
                return new[] { e.TensorExp(alpha), e.TensorExp(beta) };
            }, ParityTol.Accum(1e-3), GraphCaptureExpectation.HeterogeneousInput);

        // The label posteriors gamma [T, N, C] (each valid row sums to one) from the same lattice.
        yield return new OpCase("TensorCTCLabelPosteriors[T5,N2,C4]", "loss",
            e => e.TensorCTCLabelPosteriors(latticeLp.F(), latticeTargets, new[] { 5, 4 },
                new[] { 2, 2 }, 0),
            e => e.TensorCTCLabelPosteriors(latticeLp.D(), latticeTargets, new[] { 5, 4 },
                new[] { 2, 2 }, 0),
            ParityTol.Accum(1e-3), opMethod: "TensorCTCLabelPosteriors",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // Optimal assignment (Hungarian / Jonker-Volgenant): integer columns per row, projected through an embedding
        // lookup so the parity harness compares T-typed values. Distinct random costs give a unique optimum.
        var assignmentCost = OpInput.Rand(5412, new[] { 2, 5, 5 });
        yield return new OpCase("TensorLinearSumAssignment[2,5,5]", "optimization",
            e => ProjectIndices(e, e.TensorLinearSumAssignment(assignmentCost.F()), 8),
            e => ProjectIndicesDouble(e, e.TensorLinearSumAssignment(assignmentCost.D()), 8),
            ParityTol.Exact, opMethod: "TensorLinearSumAssignment", gpuMinimumKernelLaunches: 2,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput);

        // Batched spectral filter: 4D input [B,C,H,W], complex filter matching [H,W].
        var sfIn = OpInput.Rand(5420, new[] { 1, 2, 4, 8 });
        var fRe = OpInput.Rand(5421, new[] { 4, 8 });
        var fIm = OpInput.Rand(5422, new[] { 4, 8 });
        // FOUND (quarantined): GPU batched spectral filter diverges ~0.79 abs (CPU 50 ULP vs
        // oracle) — same GPU FFT-kernel family as NativeSpectralFilter / wideband / 2D-IFFT.
        yield return new OpCase("NativeSpectralFilterBatch[1,2,4,8]", "audio",
            e => e.NativeSpectralFilterBatch(sfIn.F(), fRe.CF(fIm)), e => e.NativeSpectralFilterBatch(sfIn.D(), fRe.CD(fIm)),
            ParityTol.Accum(2e-3), opMethod: "NativeSpectralFilterBatch",
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    // rows x classes log-softmaxed scores from a fixed smooth pattern (row r, class c: 1.5 sin(0.7 (r * classes + c))).
    private static double[] CtcLogSoftmaxRows(int rows, int classes)
    {
        var values = new double[rows * classes];
        for (int r = 0; r < rows; r++)
        {
            double sum = 0;
            for (int c = 0; c < classes; c++) sum += Math.Exp(1.5 * Math.Sin(0.7 * (r * classes + c)));
            double logSum = Math.Log(sum);
            for (int c = 0; c < classes; c++) values[r * classes + c] = 1.5 * Math.Sin(0.7 * (r * classes + c)) - logSum;
        }
        return values;
    }

    // Spherical harmonics, multiresolution hash encoding, gaussian rasterization.
    public static IEnumerable<OpCase> NerfSplatSh()
    {
        // SH: shCoefficients [numGaussians, basisCount=(deg+1)^2, channels], viewDirections [N,3].
        var shC = OpInput.Rand(5300, new[] { 4, 9, 3 });
        var viewDir = OpInput.Rand(5301, new[] { 4, 3 }, -1, 1);
        yield return new OpCase("EvaluateSphericalHarmonics[4,9,3;deg2]", "geometry",
            e => e.EvaluateSphericalHarmonics(shC.F(), viewDir.F(), 2),
            e => e.EvaluateSphericalHarmonics(shC.D(), viewDir.D(), 2),
            ParityTol.Accum(1e-3), opMethod: "EvaluateSphericalHarmonics");

        // Multiresolution hash encoding: positions [5,3], 2 levels of [16,2] tables.
        var pos = OpInput.Rand(5310, new[] { 5, 3 }, 0.0, 1.0);
        var t0 = OpInput.Rand(5311, new[] { 16, 2 });
        var t1 = OpInput.Rand(5312, new[] { 16, 2 });
        yield return new OpCase("MultiresolutionHashEncoding[5,3;2lvl]", "encoding",
            e => e.MultiresolutionHashEncoding(pos.F(), new[] { t0.F(), t1.F() }, 4, 2.0, 2),
            e => e.MultiresolutionHashEncoding(pos.D(), new[] { t0.D(), t1.D() }, 4, 2.0, 2),
            ParityTol.Accum(1e-3), opMethod: "MultiresolutionHashEncoding");

        // Gaussian rasterization: 3 gaussians into an 8x8 RGB image.
        var means = OpInput.Rand(5320, new[] { 3, 2 }, 1.0, 7.0);
        var cov = OpInput.From(new double[] { 2, 0, 2, 3, 0.5, 2, 2, -0.5, 2.5 }, new[] { 3, 3 });
        var colors = OpInput.Rand(5321, new[] { 3, 3 }, 0.0, 1.0);
        var opac = OpInput.Rand(5322, new[] { 3 }, 0.3, 1.0);
        var depths = OpInput.Rand(5323, new[] { 3 }, 0.5, 5.0);
        yield return new OpCase("RasterizeGaussians[3g;8x8]", "geometry",
            e => e.RasterizeGaussians(means.F(), cov.F(), colors.F(), opac.F(), depths.F(), 8, 8, 16),
            e => e.RasterizeGaussians(means.D(), cov.D(), colors.D(), opac.D(), depths.D(), 8, 8, 16),
            ParityTol.Accum(1e-3), opMethod: "RasterizeGaussians");
    }

    // Fused-linear maxout + spectral filter.
    public static IEnumerable<OpCase> MaxoutSpectral()
    {
        // Maxout: input [4,8], weights [8, units*numPieces=12], numPieces 3 -> [4,4].
        var mIn = OpInput.Rand(5200, new[] { 4, 8 });
        var mW = OpInput.Rand(5201, new[] { 8, 12 });
        yield return new OpCase("FusedLinearMaxout[4,8;w8,12;p3]", "matmul",
            e => e.FusedLinearMaxout(mIn.F(), mW.F(), null, 3),
            e => e.FusedLinearMaxout(mIn.D(), mW.D(), null, 3),
            ParityTol.Accum(1e-3), opMethod: "FusedLinearMaxout")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        // Spectral filter: real input [4,8], complex filter [4,8] (matching spatial dims).
        var sfIn = OpInput.Rand(5210, new[] { 4, 8 });
        var fRe = OpInput.Rand(5211, new[] { 4, 8 });
        var fIm = OpInput.Rand(5212, new[] { 4, 8 });
        // FOUND (quarantined): GPU spectral-filter (FFT-based) diverges ~0.93 abs while CPU matches
        // oracle (49 ULP) — same GPU FFT-kernel family as the wideband/2D-IFFT divergences.
        yield return new OpCase("NativeSpectralFilter[4,8]", "audio",
            e => e.NativeSpectralFilter(sfIn.F(), fRe.CF(fIm)), e => e.NativeSpectralFilter(sfIn.D(), fRe.CD(fIm)),
            ParityTol.Accum(2e-3), opMethod: "NativeSpectralFilter",
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    // BCE backward, scatter-max/softmax backward, deform-mask backward, reduce-max backward.
    public static IEnumerable<OpCase> BceScatterMaskBwd()
    {
        var pred = OpInput.Rand(5100, new[] { 4, 6 }, 0.01, 0.99);
        var tgt = OpInput.Rand(5101, new[] { 4, 6 }, 0.0, 1.0);
        yield return new OpCase("TensorBinaryCrossEntropyBackward[4,6]", "loss",
            e => e.TensorBinaryCrossEntropyBackward(pred.F(), tgt.F(), 1e-7f),
            e => e.TensorBinaryCrossEntropyBackward(pred.D(), tgt.D(), 1e-7),
            ParityTol.Accum(1e-3), opMethod: "TensorBinaryCrossEntropyBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // ScatterMax backward: gradOutput [4], argmax [4] (positions into source [6]).
        var smgo = OpInput.Rand(5110, new[] { 4 });
        yield return new OpCase("ScatterMaxBackward[4->6]", "index",
            e => e.ScatterMaxBackward(smgo.F(), new Tensor<int>(new[] { 0, 1, 2, 3 }, new[] { 4 }), new[] { 6 }, 0),
            e => e.ScatterMaxBackward(smgo.D(), new Tensor<int>(new[] { 0, 1, 2, 3 }, new[] { 4 }), new[] { 6 }, 0),
            ParityTol.Exact, opMethod: "ScatterMaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // ScatterSoftmax backward: gradOutput [6], indices group ids [6]. The `output` operand MUST be
        // a real scatter-softmax (derived from the forward on the same indices) — softmax backward's
        // contract assumes a valid post-softmax distribution, so a random buffer wouldn't exercise it.
        var ssgo = OpInput.Rand(5120, new[] { 6 });
        var ssScore = OpInput.Rand(5121, new[] { 6 });
        yield return new OpCase("ScatterSoftmaxBackward[6]", "activation",
            e => e.ScatterSoftmaxBackward(ssgo.F(), e.ScatterSoftmax(ssScore.F(), new Tensor<int>(new[] { 0, 0, 1, 1, 2, 2 }, new[] { 6 }), 0), new Tensor<int>(new[] { 0, 0, 1, 1, 2, 2 }, new[] { 6 }), 0),
            e => e.ScatterSoftmaxBackward(ssgo.D(), e.ScatterSoftmax(ssScore.D(), new Tensor<int>(new[] { 0, 0, 1, 1, 2, 2 }, new[] { 6 }), 0), new Tensor<int>(new[] { 0, 0, 1, 1, 2, 2 }, new[] { 6 }), 0),
            ParityTol.Accum(1e-3), opMethod: "ScatterSoftmaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // Deformable-conv mask backward: mask channels = kh*kw*deformGroups = 9.
        var dcIn = OpInput.Rand(5130, new[] { 1, 2, 8, 8 });
        var dcK = OpInput.Rand(5131, new[] { 3, 2, 3, 3 });
        var dcOff = OpInput.Rand(5132, new[] { 1, 18, 8, 8 }, -1, 1);
        var dcMask = OpInput.Rand(5133, new[] { 1, 9, 8, 8 }, 0.0, 1.0);
        var dcGo = OpInput.Rand(5134, new[] { 1, 3, 8, 8 });
        var s1 = new[] { 1, 1 };
        yield return new OpCase("DeformableConv2DBackwardMask[1,3,8,8]", "conv",
            e => e.DeformableConv2DBackwardMask(dcGo.F(), dcIn.F(), dcK.F(), dcOff.F(), dcMask.F(), s1, s1, s1),
            e => e.DeformableConv2DBackwardMask(dcGo.D(), dcIn.D(), dcK.D(), dcOff.D(), dcMask.D(), s1, s1, s1),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2DBackwardMask", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // ReduceMax backward: global max, gradOutput [1], maxIndices flat position into [4,6].
        var rmgo = OpInput.Rand(5140, new[] { 1 });
        yield return new OpCase("ReduceMaxBackward[4,6;global]", "reduction",
            e => e.ReduceMaxBackward(rmgo.F(), new[] { 5 }, new[] { 4, 6 }),
            e => e.ReduceMaxBackward(rmgo.D(), new[] { 5 }, new[] { 4, 6 }),
            ParityTol.Exact, opMethod: "ReduceMaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // ReduceMax backward over many indices with repeats, as attention's per-row max produces: 384 gradients
        // scattered into [16,24], several onto the same cell. The GPU path is one scatter-add launch (AiDotNet#1804).
        var rmmGo = OpInput.Rand(5141, new[] { 384 });
        var rmmIdx = new int[384];
        for (int i = 0; i < rmmIdx.Length; i++) rmmIdx[i] = (i * 37 + i / 5) % (16 * 24) / 3 * 3;
        yield return new OpCase("ReduceMaxBackward[16,24;384 repeated]", "reduction",
            e => e.ReduceMaxBackward(rmmGo.F(), rmmIdx, new[] { 16, 24 }),
            e => e.ReduceMaxBackward(rmmGo.D(), rmmIdx, new[] { 16, 24 }),
            ParityTol.Accum(1e-5), opMethod: "ReduceMaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    // Trilinear backward, multi-head graph attention, occupancy-grid update.
    public static IEnumerable<OpCase> TrilinearBwdMhgaGrid()
    {
        var grid = OpInput.Rand(5000, new[] { 4, 4, 4, 2 });
        var posns = OpInput.Rand(5001, new[] { 5, 3 }, 0.0, 3.0);
        var tgo = OpInput.Rand(5002, new[] { 5, 2 });
        yield return new OpCase("TensorTrilinearInterpolateBackward[4,4,4,2]", "resize",
            e => e.TensorTrilinearInterpolateBackward(tgo.F(), grid.F(), posns.F()),
            e => e.TensorTrilinearInterpolateBackward(tgo.D(), grid.D(), posns.D()),
            ParityTol.Accum(1e-3), opMethod: "TensorTrilinearInterpolateBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Multi-head graph attention: nodeFeatures [1,4,6], headWeights [numHeads=2, inF=6, headDim=3].
        var nf = OpInput.Rand(5010, new[] { 1, 4, 6 });
        var eSrc = new Tensor<int>(new[] { 0, 1, 2, 3, 0, 1 }, new[] { 6 });
        var eTgt = new Tensor<int>(new[] { 1, 2, 3, 0, 2, 3 }, new[] { 6 });
        var hw = OpInput.Rand(5011, new[] { 2, 6, 3 });
        var aS = OpInput.Rand(5012, new[] { 2, 3 });
        var aT = OpInput.Rand(5013, new[] { 2, 3 });
        yield return new OpCase("MultiHeadGraphAttention[1,4,6;h2]", "attention",
            e => e.MultiHeadGraphAttention(nf.F(), eSrc, eTgt, hw.F(), aS.F(), aT.F(), 0.2, true, out _),
            e => e.MultiHeadGraphAttention(nf.D(), eSrc, eTgt, hw.D(), aS.D(), aT.D(), 0.2, true, out _),
            ParityTol.Accum(1e-3), opMethod: "MultiHeadGraphAttention",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput)
        {
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                var output = e.MultiHeadGraphAttention(nf.F(), eSrc, eTgt, hw.F(), aS.F(), aT.F(), 0.2, true, out var coefficients);
                return new[] { output, coefficients };
            },
            RunDoubleOutputs = e =>
            {
                var output = e.MultiHeadGraphAttention(nf.D(), eSrc, eTgt, hw.D(), aS.D(), aT.D(), 0.2, true, out var coefficients);
                return new[] { output, coefficients };
            }
        };

        // Sparse (CSR) graph attention: 2 graphs of 4 nodes, 2 heads x 3 features, self-loops plus a ring.
        var csrGraph = new CsrGraph(4, new[] { 0, 2, 4, 6, 8 }, new[] { 0, 1, 1, 2, 2, 3, 0, 3 });
        var csrWh = OpInput.Rand(5014, new[] { 8, 6 });
        var csrAttn = OpInput.Rand(5015, new[] { 2, 6 });
        yield return new OpCase("GraphAttentionCsr[2x4,h2f3]", "attention",
            e => e.GraphAttentionCsr(csrWh.F(), csrAttn.F(), csrGraph, 0.2),
            e => e.GraphAttentionCsr(csrWh.D(), csrAttn.D(), csrGraph, 0.2),
            ParityTol.Accum(1e-3), opMethod: "GraphAttentionCsr");

        // Occupancy-grid update: grid [64]=(gridSize 4)^3, densities [5], positions [5,3] in [0,4).
        var occ = OpInput.Rand(5020, new[] { 64 }, 0.0, 1.0);
        var dens = OpInput.Rand(5021, new[] { 5 }, 0.0, 1.0);
        var opos = OpInput.Rand(5022, new[] { 5, 3 }, 0.0, 3.99);
        yield return new OpCase("UpdateOccupancyGrid[64;5pts]", "geometry",
            e => e.UpdateOccupancyGrid(occ.F(), dens.F(), opos.F(), 4, 0.5f, 0.9f),
            e => e.UpdateOccupancyGrid(occ.D(), dens.D(), opos.D(), 4, 0.5, 0.9),
            ParityTol.Accum(1e-3), opMethod: "UpdateOccupancyGrid");
    }

    // Flash-attention backward (forward-then-backward), fused linear+CE, trilinear, hier-softmax.
    public static IEnumerable<OpCase> FlashBwdFusedTrilinear()
    {
        const double scale = 0.35355339059;
        var q = OpInput.Rand(4900, new[] { 1, 2, 4, 8 });
        var k = OpInput.Rand(4901, new[] { 1, 2, 4, 8 });
        var v = OpInput.Rand(4902, new[] { 1, 2, 4, 8 });
        var fgo = OpInput.Rand(4903, new[] { 1, 2, 4, 8 });
        yield return new OpCase("FlashAttentionBackward[1,2,4,8]", "attention",
            e => { var o = e.FlashAttention(q.F(), k.F(), v.F(), scale, false, out var st, null); return e.FlashAttentionBackward(fgo.F(), q.F(), k.F(), v.F(), o, st, scale, false, out _, out _, out _); },
            e => { var o = e.FlashAttention(q.D(), k.D(), v.D(), scale, false, out var st, null); return e.FlashAttentionBackward(fgo.D(), q.D(), k.D(), v.D(), o, st, scale, false, out _, out _, out _); },
            ParityTol.Accum(1e-3), opMethod: "FlashAttentionBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel)
        {
            GraphCaptureExpectation = GraphCaptureExpectation.BackwardKernel,
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                var output = e.FlashAttention(q.F(), k.F(), v.F(), scale, false, out var stats, null);
                var chained = e.FlashAttentionBackward(fgo.F(), q.F(), k.F(), v.F(), output, stats, scale, false, out var gradQuery, out var gradKey, out var gradValue);
                return new[] { chained, gradQuery, gradKey, gradValue };
            },
            RunDoubleOutputs = e =>
            {
                var output = e.FlashAttention(q.D(), k.D(), v.D(), scale, false, out var stats, null);
                var chained = e.FlashAttentionBackward(fgo.D(), q.D(), k.D(), v.D(), output, stats, scale, false, out var gradQuery, out var gradKey, out var gradValue);
                return new[] { chained, gradQuery, gradKey, gradValue };
            }
        };

        // Fused linear + cross-entropy with integer targets.
        var hid = OpInput.Rand(4910, new[] { 4, 8 });
        var wt = OpInput.Rand(4911, new[] { 8, 6 });
        var bs = OpInput.Rand(4912, new[] { 6 });
        var tgt = new Tensor<int>(new[] { 0, 3, 5, 1 }, new[] { 4 });
        yield return new OpCase("FusedLinearCrossEntropyWithLogits[4,8;v6]", "loss",
            e => e.FusedLinearCrossEntropyWithLogits(hid.F(), wt.F(), bs.F(), tgt),
            e => e.FusedLinearCrossEntropyWithLogits(hid.D(), wt.D(), bs.D(), tgt),
            ParityTol.Accum(1e-3), opMethod: "FusedLinearCrossEntropyWithLogits",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.FusedLinearCrossEntropyWithLogits_Tensor_T_Tensor_T_Tensor_T_Tensor_Int32);

        // Trilinear interpolation: grid [D,H,W,C]=[4,4,4,2], positions [5,3] in range.
        var grid = OpInput.Rand(4920, new[] { 4, 4, 4, 2 });
        var posns = OpInput.Rand(4921, new[] { 5, 3 }, 0.0, 3.0);
        yield return new OpCase("TensorTrilinearInterpolate[4,4,4,2;5pts]", "resize",
            e => e.TensorTrilinearInterpolate(grid.F(), posns.F()),
            e => e.TensorTrilinearInterpolate(grid.D(), posns.D()),
            ParityTol.Accum(1e-3), opMethod: "TensorTrilinearInterpolate")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        // Hierarchical softmax: input [4,8], nodeWeights [numClasses-1=3, 8], numClasses 4.
        var hsIn = OpInput.Rand(4930, new[] { 4, 8 });
        var hsW = OpInput.Rand(4931, new[] { 3, 8 });
        yield return new OpCase("FusedHierarchicalSoftmax[4,8;c4]", "activation",
            e => e.FusedHierarchicalSoftmax(hsIn.F(), hsW.F(), 4),
            e => e.FusedHierarchicalSoftmax(hsIn.D(), hsW.D(), 4),
            ParityTol.Accum(1e-3), opMethod: "FusedHierarchicalSoftmax")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
    }

    // Attention backwards (SDPA / GQA / graph) + scatter-mean backward.
    public static IEnumerable<OpCase> AttentionGraphBwd()
    {
        const double scale = 0.35355339059; // 1/sqrt(8)
        // SDPA backward: q/k/v/gradOutput [1,2,4,8], attnWeights [1,2,4,4].
        var q = OpInput.Rand(4800, new[] { 1, 2, 4, 8 });
        var k = OpInput.Rand(4801, new[] { 1, 2, 4, 8 });
        var v = OpInput.Rand(4802, new[] { 1, 2, 4, 8 });
        var sgo = OpInput.Rand(4803, new[] { 1, 2, 4, 8 });
        // attentionWeights are FORWARD-derived (real post-softmax weights from the matching SDPA forward),
        // not random — the backward's contract assumes valid softmax weights.
        yield return new OpCase("ScaledDotProductAttentionBackward[1,2,4,8]", "attention",
            e => { e.ScaledDotProductAttention(q.F(), k.F(), v.F(), (Tensor<bool>?)null, scale, out var aw); return e.ScaledDotProductAttentionBackward(sgo.F(), q.F(), k.F(), v.F(), aw, scale, out _, out _, out _); },
            e => { e.ScaledDotProductAttention(q.D(), k.D(), v.D(), (Tensor<bool>?)null, scale, out var aw); return e.ScaledDotProductAttentionBackward(sgo.D(), q.D(), k.D(), v.D(), aw, scale, out _, out _, out _); },
            ParityTol.Accum(1e-3), opMethod: "ScaledDotProductAttentionBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel)
        {
            GraphCaptureExpectation = GraphCaptureExpectation.BackwardKernel,
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                e.ScaledDotProductAttention(q.F(), k.F(), v.F(), (Tensor<bool>?)null, scale, out var weights);
                var chained = e.ScaledDotProductAttentionBackward(sgo.F(), q.F(), k.F(), v.F(), weights, scale, out var gradQuery, out var gradKey, out var gradValue);
                return new[] { chained, gradQuery, gradKey, gradValue };
            },
            RunDoubleOutputs = e =>
            {
                e.ScaledDotProductAttention(q.D(), k.D(), v.D(), (Tensor<bool>?)null, scale, out var weights);
                var chained = e.ScaledDotProductAttentionBackward(sgo.D(), q.D(), k.D(), v.D(), weights, scale, out var gradQuery, out var gradKey, out var gradValue);
                return new[] { chained, gradQuery, gradKey, gradValue };
            }
        };

        // GQA backward: q/gradOutput [1,4,4,8], k/v [1,2,4,8], attnWeights [1,4,4,4].
        var gq = OpInput.Rand(4810, new[] { 1, 4, 4, 8 });
        var gk = OpInput.Rand(4811, new[] { 1, 2, 4, 8 });
        var gv = OpInput.Rand(4812, new[] { 1, 2, 4, 8 });
        var ggo = OpInput.Rand(4813, new[] { 1, 4, 4, 8 });
        // attentionWeights FORWARD-derived from the matching GQA forward (numQueriesPerKV=2), not random.
        yield return new OpCase("GroupedQueryAttentionBackward[1,4,4,8]", "attention",
            e => { e.GroupedQueryAttention(gq.F(), gk.F(), gv.F(), 2, scale, false, out var aw); return e.GroupedQueryAttentionBackward(ggo.F(), gq.F(), gk.F(), gv.F(), aw, 2, scale, out _, out _, out _); },
            e => { e.GroupedQueryAttention(gq.D(), gk.D(), gv.D(), 2, scale, false, out var aw); return e.GroupedQueryAttentionBackward(ggo.D(), gq.D(), gk.D(), gv.D(), aw, 2, scale, out _, out _, out _); },
            ParityTol.Accum(1e-3), opMethod: "GroupedQueryAttentionBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel)
        {
            GraphCaptureExpectation = GraphCaptureExpectation.BackwardKernel,
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                e.GroupedQueryAttention(gq.F(), gk.F(), gv.F(), 2, scale, false, out var weights);
                var chained = e.GroupedQueryAttentionBackward(ggo.F(), gq.F(), gk.F(), gv.F(), weights, 2, scale, out var gradQuery, out var gradKey, out var gradValue);
                return new[] { chained, gradQuery, gradKey, gradValue };
            },
            RunDoubleOutputs = e =>
            {
                e.GroupedQueryAttention(gq.D(), gk.D(), gv.D(), 2, scale, false, out var weights);
                var chained = e.GroupedQueryAttentionBackward(ggo.D(), gq.D(), gk.D(), gv.D(), weights, 2, scale, out var gradQuery, out var gradKey, out var gradValue);
                return new[] { chained, gradQuery, gradKey, gradValue };
            }
        };

        // Graph attention backward: nodeFeatures/gradOutput [1,4,6], edges [6], coeffs [6].
        var nf = OpInput.Rand(4820, new[] { 1, 4, 6 });
        var ngo = OpInput.Rand(4821, new[] { 1, 4, 6 });
        var eSrc = new Tensor<int>(new[] { 0, 1, 2, 3, 0, 1 }, new[] { 6 });
        var eTgt = new Tensor<int>(new[] { 1, 2, 3, 0, 2, 3 }, new[] { 6 });
        var aSrc = OpInput.Rand(4822, new[] { 6 });
        var aTgt = OpInput.Rand(4823, new[] { 6 });
        var coeffs = OpInput.Rand(4824, new[] { 6 }, 0.0, 1.0);
        yield return new OpCase("GraphAttentionBackward[1,4,6;6edges]", "attention",
            e => e.GraphAttentionBackward(ngo.F(), nf.F(), eSrc, eTgt, aSrc.F(), aTgt.F(), coeffs.F(), 0.2, out _, out _, out _),
            e => e.GraphAttentionBackward(ngo.D(), nf.D(), eSrc, eTgt, aSrc.D(), aTgt.D(), coeffs.D(), 0.2, out _, out _, out _),
            ParityTol.Accum(1e-3), opMethod: "GraphAttentionBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel)
        {
            GraphCaptureExpectation = GraphCaptureExpectation.BackwardKernel,
            GraphCaptureSignatureConstraint = GraphCaptureSignatureConstraint.HeterogeneousInput,
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                var chained = e.GraphAttentionBackward(ngo.F(), nf.F(), eSrc, eTgt, aSrc.F(), aTgt.F(), coeffs.F(), 0.2, out var gradNodes, out var gradSource, out var gradTarget);
                return new[] { chained, gradNodes, gradSource, gradTarget };
            },
            RunDoubleOutputs = e =>
            {
                var chained = e.GraphAttentionBackward(ngo.D(), nf.D(), eSrc, eTgt, aSrc.D(), aTgt.D(), coeffs.D(), 0.2, out var gradNodes, out var gradSource, out var gradTarget);
                return new[] { chained, gradNodes, gradSource, gradTarget };
            }
        };

        // Scatter-mean backward: gradOutput [4,6], indices [3], counts [4], source [3,6].
        var smgo = OpInput.Rand(4830, new[] { 4, 6 });
        yield return new OpCase("ScatterMeanBackward[4,6;idx3]", "index",
            e => e.ScatterMeanBackward(smgo.F(), new Tensor<int>(new[] { 0, 2, 3 }, new[] { 3 }), new Tensor<int>(new[] { 1, 1, 1, 1 }, new[] { 4 }), new[] { 3, 6 }, 0),
            e => e.ScatterMeanBackward(smgo.D(), new Tensor<int>(new[] { 0, 2, 3 }, new[] { 3 }), new Tensor<int>(new[] { 1, 1, 1, 1 }, new[] { 4 }), new[] { 3, 6 }, 0),
            ParityTol.Ulp(4), opMethod: "ScatterMeanBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    // Masked-fill, index-put, fused-linear backward, graph attention.
    public static IEnumerable<OpCase> MaskedGraphFusedBwd()
    {
        // Masked fill with a fixed checkerboard bool mask.
        var mfT = OpInput.Rand(4700, new[] { 4, 6 });
        var maskData = new bool[24];
        for (int i = 0; i < 24; i++) maskData[i] = (i % 2) == 0;
        yield return new OpCase("TensorMaskedFill[4,6;checker]", "index",
            e => e.TensorMaskedFill(mfT.F(), new Tensor<bool>((bool[])maskData.Clone(), new[] { 4, 6 }), 0f),
            e => e.TensorMaskedFill(mfT.D(), new Tensor<bool>((bool[])maskData.Clone(), new[] { 4, 6 }), 0.0),
            ParityTol.Exact, opMethod: "TensorMaskedFill",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorMaskedFill_Tensor_T_Tensor_Boolean_T);

        Bit[] bitMaskData = maskData.Select(value => value ? Bit.True : Bit.False).ToArray();
        yield return new OpCase("TensorMaskedFill[4,6;checker-bit]", "index",
            e => e.TensorMaskedFill(mfT.F(), new Tensor<Bit>((Bit[])bitMaskData.Clone(), new[] { 4, 6 }), 0f),
            e => e.TensorMaskedFill(mfT.D(), new Tensor<Bit>((Bit[])bitMaskData.Clone(), new[] { 4, 6 }), 0.0),
            ParityTol.Exact, opMethod: "TensorMaskedFill",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorMaskedFill_Tensor_T_Tensor_Bit_T);

        // Index-put: advanced (row,col) indexing, no accumulate.
        var ipT = OpInput.Rand(4710, new[] { 4, 6 });
        var ipSrc = OpInput.Rand(4711, new[] { 3 });
        yield return new OpCase("TensorIndexPut[4,6;3pts]", "index",
            e => e.TensorIndexPut(ipT.F(), new[] { new Tensor<int>(new[] { 0, 1, 2 }, new[] { 3 }), new Tensor<int>(new[] { 0, 2, 4 }, new[] { 3 }) }, ipSrc.F(), false),
            e => e.TensorIndexPut(ipT.D(), new[] { new Tensor<int>(new[] { 0, 1, 2 }, new[] { 3 }), new Tensor<int>(new[] { 0, 2, 4 }, new[] { 3 }) }, ipSrc.D(), false),
            ParityTol.Exact, opMethod: "TensorIndexPut",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);

        // Fused-linear backward: input [4,8], weights [8,6], preActivation/gradOutput [4,6].
        var flIn = OpInput.Rand(4720, new[] { 4, 8 });
        var flW = OpInput.Rand(4721, new[] { 8, 6 });
        var flPre = OpInput.Rand(4722, new[] { 4, 6 });
        var flGo = OpInput.Rand(4723, new[] { 4, 6 });
        yield return new OpCase("FusedLinearBackward[4,8;w8,6]", "matmul",
            e => e.FusedLinearBackward(flGo.F(), flIn.F(), flW.F(), flPre.F(), FusedActivationType.None, out _, out _),
            e => e.FusedLinearBackward(flGo.D(), flIn.D(), flW.D(), flPre.D(), FusedActivationType.None, out _, out _),
            ParityTol.Accum(1e-3), opMethod: "FusedLinearBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Graph attention: nodeFeatures [1,4,6], edges [6], attnSrc/Tgt [6].
        var nf = OpInput.Rand(4730, new[] { 1, 4, 6 });
        var eSrc = new Tensor<int>(new[] { 0, 1, 2, 3, 0, 1 }, new[] { 6 });
        var eTgt = new Tensor<int>(new[] { 1, 2, 3, 0, 2, 3 }, new[] { 6 });
        var aSrc = OpInput.Rand(4731, new[] { 6 });
        var aTgt = OpInput.Rand(4732, new[] { 6 });
        yield return new OpCase("GraphAttention[1,4,6;6edges]", "attention",
            e => e.GraphAttention(nf.F(), eSrc, eTgt, aSrc.F(), aTgt.F(), 0.2, out _),
            e => e.GraphAttention(nf.D(), eSrc, eTgt, aSrc.D(), aTgt.D(), 0.2, out _),
            ParityTol.Accum(1e-3), opMethod: "GraphAttention",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);
    }

    // Grouped-deformable backwards, log-variance backward, scatter-reduce, equals.
    public static IEnumerable<OpCase> GroupedDeformBwdMisc()
    {
        var gin = OpInput.Rand(4600, new[] { 1, 4, 8, 8 });
        var gk = OpInput.Rand(4601, new[] { 4, 2, 3, 3 });
        var goff = OpInput.Rand(4602, new[] { 1, 18, 8, 8 }, -1, 1);
        var ggo = OpInput.Rand(4603, new[] { 1, 4, 8, 8 });
        var s = new[] { 1, 1 };
        yield return new OpCase("DeformableConv2DGroupedBackwardInput[1,4,8,8;g2]", "conv",
            e => e.DeformableConv2DGroupedBackwardInput(ggo.F(), gin.F(), gk.F(), goff.F(), null, new[] { 1, 4, 8, 8 }, s, s, s, 2, 1),
            e => e.DeformableConv2DGroupedBackwardInput(ggo.D(), gin.D(), gk.D(), goff.D(), null, new[] { 1, 4, 8, 8 }, s, s, s, 2, 1),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2DGroupedBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("DeformableConv2DGroupedBackwardKernel[1,4,8,8;g2]", "conv",
            e => e.DeformableConv2DGroupedBackwardKernel(ggo.F(), gin.F(), goff.F(), null, new[] { 4, 2, 3, 3 }, s, s, s, 2, 1),
            e => e.DeformableConv2DGroupedBackwardKernel(ggo.D(), gin.D(), goff.D(), null, new[] { 4, 2, 3, 3 }, s, s, s, 2, 1),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2DGroupedBackwardKernel", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("DeformableConv2DGroupedBackwardOffset[1,4,8,8;g2]", "conv",
            e => e.DeformableConv2DGroupedBackwardOffset(ggo.F(), gin.F(), gk.F(), goff.F(), null, s, s, s, 2, 1),
            e => e.DeformableConv2DGroupedBackwardOffset(ggo.D(), gin.D(), gk.D(), goff.D(), null, s, s, s, 2, 1),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2DGroupedBackwardOffset", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Log-variance backward (global axes).
        var lgo = OpInput.Rand(4610, new[] { 1 });
        var lin = OpInput.Rand(4611, new[] { 4, 6 });
        var lmean = OpInput.Rand(4612, new[] { 1 });
        var lvar = OpInput.RandPositive(4613, new[] { 1 }, 0.5, 2.0);
        yield return new OpCase("ReduceLogVarianceBackward[4,6;global]", "reduction",
            e => e.ReduceLogVarianceBackward(lgo.F(), lin.F(), lmean.F(), lvar.F(), new[] { 0, 1 }),
            e => e.ReduceLogVarianceBackward(lgo.D(), lin.D(), lmean.D(), lvar.D(), new[] { 0, 1 }),
            ParityTol.Accum(1e-3), opMethod: "ReduceLogVarianceBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Scatter-reduce (Sum): indices and source share shape; distinct rows -> deterministic.
        var srT = OpInput.Rand(4620, new[] { 4, 6 });
        var srSrc = OpInput.Rand(4621, new[] { 3, 6 });
        // Deliberate collision: src rows 0 and 1 both index dest row 0, so Sum mode actually accumulates
        // two contributions there (a reduce that never sums would diverge); row 2 -> dest 3.
        var srIdx = new int[] { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3 };
        yield return new OpCase("TensorScatterReduce[4,6;idx3,6;sum]", "index",
            e => e.TensorScatterReduce(srT.F(), 0, new Tensor<int>((int[])srIdx.Clone(), new[] { 3, 6 }), srSrc.F(), ScatterReduceMode.Sum, true),
            e => e.TensorScatterReduce(srT.D(), 0, new Tensor<int>((int[])srIdx.Clone(), new[] { 3, 6 }), srSrc.D(), ScatterReduceMode.Sum, true),
            ParityTol.Ulp(4), opMethod: "TensorScatterReduce",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);

        // Elementwise equals-scalar (no exact matches -> all zeros; deterministic).
        var eqT = OpInput.Rand(4630, new[] { 4, 6 });
        yield return new OpCase("TensorEquals[4,6;==0.5]", "comparison",
            e => e.TensorEquals(eqT.F(), 0.5f), e => e.TensorEquals(eqT.D(), 0.5),
            ParityTol.Exact, opMethod: "TensorEquals");
    }

    // SpiralConv backwards + positional-encoding backward.
    public static IEnumerable<OpCase> SpiralBwdPosEnc()
    {
        // outputGradient [V=6, Cout=5]; spiral [6,3]; weights [5, Cin*L=12]; Cin=4.
        var go = OpInput.Rand(4500, new[] { 6, 5 });
        var spiral = new Tensor<int>(new[] { 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 0, 5, 0, 1 }, new[] { 6, 3 });
        var w = OpInput.Rand(4501, new[] { 5, 12 });
        var vf = OpInput.Rand(4502, new[] { 6, 4 });
        yield return new OpCase("SpiralConvBackwardInput[6,5]", "conv",
            e => e.SpiralConvBackwardInput(go.F(), spiral, w.F(), 4),
            e => e.SpiralConvBackwardInput(go.D(), spiral, w.D(), 4),
            ParityTol.Accum(1e-3), opMethod: "SpiralConvBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("SpiralConvBackwardWeights[6,5]", "conv",
            e => e.SpiralConvBackwardWeights(go.F(), vf.F(), spiral),
            e => e.SpiralConvBackwardWeights(go.D(), vf.D(), spiral),
            ParityTol.Accum(1e-3), opMethod: "SpiralConvBackwardWeights", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("SpiralConvBackwardBias[6,5]", "conv",
            e => e.SpiralConvBackwardBias(go.F()), e => e.SpiralConvBackwardBias(go.D()),
            ParityTol.Ulp(8), opMethod: "SpiralConvBackwardBias", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Positional-encoding backward: positions [4,3], numFrequencies 4, encoded grad [4, 3*2*4=24].
        var pos = OpInput.Rand(4510, new[] { 4, 3 });
        var encGrad = OpInput.Rand(4511, new[] { 4, 24 });
        yield return new OpCase("PositionalEncodingBackward[4,3;freq4]", "encoding",
            e => e.PositionalEncodingBackward(pos.F(), encGrad.F(), 4),
            e => e.PositionalEncodingBackward(pos.D(), encGrad.D(), 4),
            ParityTol.Accum(1e-3), opMethod: "PositionalEncodingBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    // Complex IFFT-to-real, magnitude+phase, spiral conv.
    public static IEnumerable<OpCase> ComplexIfftSpiral()
    {
        var re1 = OpInput.Rand(4400, new[] { 8 });
        var im1 = OpInput.Rand(4401, new[] { 8 });
        yield return new OpCase("NativeComplexIFFTReal[8]", "complex",
            e => e.NativeComplexIFFTReal(re1.CF(im1)), e => e.NativeComplexIFFTReal(re1.CD(im1)),
            ParityTol.Accum(1e-3), opMethod: "NativeComplexIFFTReal",
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        var re2 = OpInput.Rand(4410, new[] { 4, 4 });
        var im2 = OpInput.Rand(4411, new[] { 4, 4 });
        // FOUND (quarantined): GPU 2D IFFT-to-real diverges ~0.38 abs (CPU 8 ULP vs oracle);
        // the 1D NativeComplexIFFTReal passes, so it's the 2D GPU FFT kernel.
        yield return new OpCase("NativeComplexIFFT2DReal[4,4]", "complex",
            e => e.NativeComplexIFFT2DReal(re2.CF(im2)), e => e.NativeComplexIFFT2DReal(re2.CD(im2)),
            ParityTol.Accum(1e-3), opMethod: "NativeComplexIFFT2DReal",
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        var reM = OpInput.Rand(4420, new[] { 4, 6 });
        var imM = OpInput.Rand(4421, new[] { 4, 6 });
        yield return new OpCase("NativeMagnitudeAndPhase[4,6]", "complex",
            e => e.NativeMagnitudeAndPhase(reM.CF(imM), out _),
            e => e.NativeMagnitudeAndPhase(reM.CD(imM), out _),
            ParityTol.Accum(1e-3), opMethod: "NativeMagnitudeAndPhase",
            graphCaptureExpectation: GraphCaptureExpectation.MixedElementTypes,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // SpiralConv: vertexFeatures [6,4], spiralIndices [6,3] int, weights [Cout=5, Cin*L=12], biases [5].
        var vf = OpInput.Rand(4430, new[] { 6, 4 });
        var spiral = new Tensor<int>(new[] { 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 0, 5, 0, 1 }, new[] { 6, 3 });
        var sw = OpInput.Rand(4431, new[] { 5, 12 });
        var sb = OpInput.Rand(4432, new[] { 5 });
        yield return new OpCase("SpiralConv[6,4;spiral6,3]", "conv",
            e => e.SpiralConv(vf.F(), spiral, sw.F(), sb.F()),
            e => e.SpiralConv(vf.D(), spiral, sw.D(), sb.D()),
            ParityTol.Accum(1e-3), opMethod: "SpiralConv",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);
    }

    // Position-sensitive RoI, octonion ops, std/var backwards.
    public static IEnumerable<OpCase> PsRoiOctonionReduceBwd()
    {
        // PsRoIAlign/Pool: input channels = outputChannels*outH*outW = 2*2*2 = 8.
        var psIn = OpInput.Rand(4300, new[] { 1, 8, 8, 8 });
        var psBoxes = OpInput.From(new double[] { 0, 0, 0, 4, 4, 0, 1, 1, 6, 6 }, new[] { 2, 5 });
        yield return new OpCase("PsRoIAlign[1,8,8,8;2roi]", "pool",
            e => e.PsRoIAlign(psIn.F(), psBoxes.F(), 2, 2, 2, 1f, 2),
            e => e.PsRoIAlign(psIn.D(), psBoxes.D(), 2, 2, 2, 1f, 2),
            ParityTol.Accum(1e-3), opMethod: "PsRoIAlign");
        yield return new OpCase("PsRoIPool[1,8,8,8;2roi]", "pool",
            e => e.PsRoIPool(psIn.F(), psBoxes.F(), 2, 2, 2, 1f),
            e => e.PsRoIPool(psIn.D(), psBoxes.D(), 2, 2, 2, 1f),
            ParityTol.Accum(1e-3), opMethod: "PsRoIPool");

        // Octonion (8-component) elementwise add + matmul.
        var oa = OpInput.Rand(4310, new[] { 2, 8 });
        var ob = OpInput.Rand(4311, new[] { 2, 8 });
        yield return new OpCase("OctonionAddTensor[2,8]", "arithmetic",
            e => e.OctonionAddTensor(oa.F(), ob.F()), e => e.OctonionAddTensor(oa.D(), ob.D()),
            ParityTol.Ulp(2), opMethod: "OctonionAddTensor");
        // Octonion matmul: input [B,F,8], weight [outF,F,8].
        var oi = OpInput.Rand(4312, new[] { 1, 4, 8 });
        var ow = OpInput.Rand(4313, new[] { 3, 4, 8 });
        yield return new OpCase("OctonionMatMulTensor[1,4,8;3,4,8]", "matmul",
            e => e.OctonionMatMulTensor(oi.F(), ow.F()), e => e.OctonionMatMulTensor(oi.D(), ow.D()),
            ParityTol.Accum(1e-3), opMethod: "OctonionMatMulTensor");

        // Std/Var backward — GLOBAL axes only: output scalar, gradOutput [1]. The mean/std stats are
        // FORWARD-derived (global ReduceMean / sqrt(ReduceVariance) of the same input), not random —
        // they must be the input's real statistics for the backward contract to be exercised.
        var bgo = OpInput.Rand(4320, new[] { 1 });
        var bin = OpInput.Rand(4321, new[] { 4, 6 });
        yield return new OpCase("StdBackward[4,6;global]", "reduction",
            e => e.StdBackward(bgo.F(), bin.F(), e.ReduceMean(bin.F(), new[] { 0, 1 }, false), e.TensorSqrt(e.ReduceVariance(bin.F(), new[] { 0, 1 }, false)), System.Array.Empty<int>()),
            e => e.StdBackward(bgo.D(), bin.D(), e.ReduceMean(bin.D(), new[] { 0, 1 }, false), e.TensorSqrt(e.ReduceVariance(bin.D(), new[] { 0, 1 }, false)), System.Array.Empty<int>()),
            ParityTol.Accum(1e-3), opMethod: "StdBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("VarBackward[4,6;global]", "reduction",
            e => e.VarBackward(bgo.F(), bin.F(), e.ReduceMean(bin.F(), new[] { 0, 1 }, false), System.Array.Empty<int>()),
            e => e.VarBackward(bgo.D(), bin.D(), e.ReduceMean(bin.D(), new[] { 0, 1 }, false), System.Array.Empty<int>()),
            ParityTol.Accum(1e-3), opMethod: "VarBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    // Locally-connected conv (+ backwards), grouped deformable conv, 3D max-pool-with-indices.
    public static IEnumerable<OpCase> LocalConvPool3D()
    {
        // LocallyConnectedConv2D: input [1,1,3,3], weights [outH,outW,outCh,inCh,kH,kW]=[2,2,2,1,2,2].
        var lcIn = OpInput.Rand(4200, new[] { 1, 1, 3, 3 });
        var lcW = OpInput.Rand(4201, new[] { 2, 2, 2, 1, 2, 2 });
        int[] lcStride = { 1, 1 };
        var lcGo = OpInput.Rand(4202, new[] { 1, 2, 2, 2 });
        yield return new OpCase("LocallyConnectedConv2D[1,1,3,3]", "conv",
            e => e.LocallyConnectedConv2D(lcIn.F(), lcW.F(), null, lcStride),
            e => e.LocallyConnectedConv2D(lcIn.D(), lcW.D(), null, lcStride),
            ParityTol.Accum(1e-3), opMethod: "LocallyConnectedConv2D");
        yield return new OpCase("LocallyConnectedConv2DBackwardInput[1,2,2,2]", "conv",
            e => e.LocallyConnectedConv2DBackwardInput(lcGo.F(), lcW.F(), new[] { 1, 1, 3, 3 }, lcStride),
            e => e.LocallyConnectedConv2DBackwardInput(lcGo.D(), lcW.D(), new[] { 1, 1, 3, 3 }, lcStride),
            ParityTol.Accum(1e-3), opMethod: "LocallyConnectedConv2DBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("LocallyConnectedConv2DBackwardWeights[1,2,2,2]", "conv",
            e => e.LocallyConnectedConv2DBackwardWeights(lcGo.F(), lcIn.F(), new[] { 2, 2, 2, 1, 2, 2 }, lcStride),
            e => e.LocallyConnectedConv2DBackwardWeights(lcGo.D(), lcIn.D(), new[] { 2, 2, 2, 1, 2, 2 }, lcStride),
            ParityTol.Accum(1e-3), opMethod: "LocallyConnectedConv2DBackwardWeights", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("LocallyConnectedConv2DBackwardBias[1,2,2,2]", "conv",
            e => e.LocallyConnectedConv2DBackwardBias(lcGo.F()), e => e.LocallyConnectedConv2DBackwardBias(lcGo.D()),
            ParityTol.Ulp(8), opMethod: "LocallyConnectedConv2DBackwardBias", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Grouped deformable conv: input [1,4,8,8], kernel [4,2,3,3] (groups=2), offset [1,18,8,8].
        var gdIn = OpInput.Rand(4210, new[] { 1, 4, 8, 8 });
        var gdK = OpInput.Rand(4211, new[] { 4, 2, 3, 3 });
        var gdOff = OpInput.Rand(4212, new[] { 1, 18, 8, 8 }, -1, 1);
        yield return new OpCase("DeformableConv2DGrouped[1,4,8,8;g2]", "conv",
            e => e.DeformableConv2DGrouped(gdIn.F(), gdK.F(), gdOff.F(), null, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }, 2, 1),
            e => e.DeformableConv2DGrouped(gdIn.D(), gdK.D(), gdOff.D(), null, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }, 2, 1),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2DGrouped");

        // 3D max-pool with indices: input [1,2,4,4,4], pool/stride [2,2,2] -> [1,2,2,2,2].
        var mp3 = OpInput.Rand(4220, new[] { 1, 2, 4, 4, 4 });
        yield return new OpCase("MaxPool3DWithIndices[1,2,4,4,4;2x2x2]", "pool",
            e => e.MaxPool3DWithIndices(mp3.F(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out _),
            e => e.MaxPool3DWithIndices(mp3.D(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out _),
            ParityTol.Exact, opMethod: "MaxPool3DWithIndices")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.HeterogeneousOutput,
            GpuReadbackContract = GpuReadbackContract.LegacyHostOutput
        };
        yield return new OpCase("MaxPool3DWithTensorIndices[1,2,4,4,4;2x2x2]", "pool",
            e => e.MaxPool3DWithTensorIndices(mp3.F(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out _),
            e => e.MaxPool3DWithTensorIndices(mp3.D(), new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, out _),
            ParityTol.Exact, opMethod: "MaxPool3DWithTensorIndices",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousOutput);
    }

    // Deformable-conv backwards, grid-sample backwards, scatter-add backward.
    public static IEnumerable<OpCase> DeformGridScatterBwd()
    {
        var dcIn = OpInput.Rand(4100, new[] { 1, 2, 8, 8 });
        var dcK = OpInput.Rand(4101, new[] { 3, 2, 3, 3 });
        var dcOff = OpInput.Rand(4102, new[] { 1, 18, 8, 8 }, -1, 1);
        var dcGo = OpInput.Rand(4103, new[] { 1, 3, 8, 8 });
        yield return new OpCase("DeformableConv2DBackwardInput[1,3,8,8]", "conv",
            e => e.DeformableConv2DBackwardInput(dcGo.F(), dcIn.F(), dcK.F(), dcOff.F(), null, new[] { 1, 2, 8, 8 }, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            e => e.DeformableConv2DBackwardInput(dcGo.D(), dcIn.D(), dcK.D(), dcOff.D(), null, new[] { 1, 2, 8, 8 }, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2DBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("DeformableConv2DBackwardKernel[1,3,8,8]", "conv",
            e => e.DeformableConv2DBackwardKernel(dcGo.F(), dcIn.F(), dcOff.F(), null, new[] { 3, 2, 3, 3 }, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            e => e.DeformableConv2DBackwardKernel(dcGo.D(), dcIn.D(), dcOff.D(), null, new[] { 3, 2, 3, 3 }, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2DBackwardKernel", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("DeformableConv2DBackwardOffset[1,3,8,8]", "conv",
            e => e.DeformableConv2DBackwardOffset(dcGo.F(), dcIn.F(), dcK.F(), dcOff.F(), null, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            e => e.DeformableConv2DBackwardOffset(dcGo.D(), dcIn.D(), dcK.D(), dcOff.D(), null, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2DBackwardOffset", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Grid-sample backwards (NHWC): input [1,4,4,2], grid [1,4,4,2], gradOutput [1,4,4,2].
        // NCHW: input/gradOutput [N,C,H,W], grid [N,outH,outW,2] (outH=outW=4 -> gradOutput [1,2,4,4]).
        var gsIn = OpInput.Rand(4110, new[] { 1, 2, 4, 4 });
        var gsGrid = OpInput.Rand(4111, new[] { 1, 4, 4, 2 }, -1, 1);
        var gsGo = OpInput.Rand(4112, new[] { 1, 2, 4, 4 });
        yield return new OpCase("GridSampleBackwardInput[1,2,4,4]", "grid",
            e => e.GridSampleBackwardInput(gsGo.F(), gsGrid.F(), new[] { 1, 2, 4, 4 }),
            e => e.GridSampleBackwardInput(gsGo.D(), gsGrid.D(), new[] { 1, 2, 4, 4 }),
            ParityTol.Accum(1e-3), opMethod: "GridSampleBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("GridSampleBackwardGrid[1,2,4,4]", "grid",
            e => e.GridSampleBackwardGrid(gsGo.F(), gsIn.F(), gsGrid.F()),
            e => e.GridSampleBackwardGrid(gsGo.D(), gsIn.D(), gsGrid.D()),
            ParityTol.Accum(1e-3), opMethod: "GridSampleBackwardGrid", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // ScatterAdd backward: gradient wrt source = gather of gradOutput at indices.
        var saGo = OpInput.Rand(4120, new[] { 4, 6 });
        var saIdx = new int[] { 0, 2, 3 };
        yield return new OpCase("ScatterAddBackward[4,6;idx3]", "index",
            e => e.ScatterAddBackward(saGo.F(), new Tensor<int>((int[])saIdx.Clone(), new[] { 3 }), new[] { 3, 6 }, 0),
            e => e.ScatterAddBackward(saGo.D(), new Tensor<int>((int[])saIdx.Clone(), new[] { 3 }), new[] { 3, 6 }, 0),
            ParityTol.Exact, opMethod: "ScatterAddBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    // Deformable conv + mesh diffusion/Laplacian.
    public static IEnumerable<OpCase> DeformMesh()
    {
        // DeformableConv2D: input [1,2,8,8], kernel [3,2,3,3], offset [1, 2*kh*kw=18, 8,8], no mask.
        var dcIn = OpInput.Rand(4000, new[] { 1, 2, 8, 8 });
        var dcK = OpInput.Rand(4001, new[] { 3, 2, 3, 3 });
        var dcOff = OpInput.Rand(4002, new[] { 1, 18, 8, 8 }, -1, 1);
        yield return new OpCase("DeformableConv2D[1,2,8,8;k3,2,3,3]", "conv",
            e => e.DeformableConv2D(dcIn.F(), dcK.F(), dcOff.F(), null, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            e => e.DeformableConv2D(dcIn.D(), dcK.D(), dcOff.D(), null, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 }),
            ParityTol.Accum(1e-3), opMethod: "DeformableConv2D");

        // Mesh diffusion conv: vertexFeatures [6,4], laplacian [6,6], weights [4,4], biases [4].
        var vf = OpInput.Rand(4010, new[] { 6, 4 });
        var lap = OpInput.Rand(4011, new[] { 6, 6 });
        var mw = OpInput.Rand(4012, new[] { 4, 4 });
        var mbias = OpInput.Rand(4013, new[] { 4 });
        yield return new OpCase("DiffusionConv[6,4;lap6,6]", "conv",
            e => e.DiffusionConv(vf.F(), lap.F(), mw.F(), mbias.F(), 0.5f),
            e => e.DiffusionConv(vf.D(), lap.D(), mw.D(), mbias.D(), 0.5),
            ParityTol.Accum(1e-3), opMethod: "DiffusionConv");

        // Mesh Laplacian of a tetrahedron (uniform weights).
        var verts = OpInput.From(new double[] { 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1 }, new[] { 4, 3 });
        var faces = new Tensor<int>(new[] { 0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3 }, new[] { 4, 3 });
        yield return new OpCase("ComputeMeshLaplacian[tet4;uniform]", "geometry",
            e => e.ComputeMeshLaplacian(verts.F(), faces, LaplacianType.Uniform),
            e => e.ComputeMeshLaplacian(verts.D(), faces, LaplacianType.Uniform),
            ParityTol.Accum(1e-3), opMethod: "ComputeMeshLaplacian",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);
    }

    // Mean-diff, stack, variance/softmax backwards.
    public static IEnumerable<OpCase> ReduceBackwardMisc()
    {
        var t = OpInput.Rand(3900, new[] { 4, 6 });
        yield return new OpCase("TensorMeanDiff[4,6]", "reduction",
            e => e.TensorMeanDiff(t.F()), e => e.TensorMeanDiff(t.D()),
            ParityTol.Ulp(8), opMethod: "TensorMeanDiff");

        var s1 = OpInput.Rand(3901, new[] { 4, 6 });
        var s2 = OpInput.Rand(3902, new[] { 4, 6 });
        yield return new OpCase("TensorStackDiff[2x4,6;ax0]", "shape",
            e => e.TensorStackDiff(new[] { s1.F(), s2.F() }, 0),
            e => e.TensorStackDiff(new[] { s1.D(), s2.D() }, 0),
            ParityTol.Exact, opMethod: "TensorStackDiff");

        // Variance backward over axis 1: gradOutput [4]. `mean` is FORWARD-derived (ReduceMean of the
        // same input over the same axis), not a random buffer, so it matches the input's real mean.
        var vgo = OpInput.Rand(3910, new[] { 4 });
        var vin = OpInput.Rand(3911, new[] { 4, 6 });
        yield return new OpCase("ReduceVarianceBackward[4,6;ax1]", "reduction",
            e => e.ReduceVarianceBackward(vgo.F(), vin.F(), e.ReduceMean(vin.F(), new[] { 1 }, false), new[] { 1 }),
            e => e.ReduceVarianceBackward(vgo.D(), vin.D(), e.ReduceMean(vin.D(), new[] { 1 }, false), new[] { 1 }),
            ParityTol.Accum(1e-3), opMethod: "ReduceVarianceBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Taylor/spherical softmax backwards [4,8] over last axis.
        var go = OpInput.Rand(3920, new[] { 4, 8 });
        // The softmax `output` operands are FORWARD-derived (TaylorSoftmax / SphericalSoftmax of the
        // same input), not random — the backward contract assumes a valid post-softmax distribution.
        var sin = OpInput.Rand(3921, new[] { 4, 8 });
        yield return new OpCase("TaylorSoftmaxBackward[4,8]", "activation",
            e => e.TaylorSoftmaxBackward(go.F(), sin.F(), e.TaylorSoftmax(sin.F(), 2, -1), 2, -1),
            e => e.TaylorSoftmaxBackward(go.D(), sin.D(), e.TaylorSoftmax(sin.D(), 2, -1), 2, -1),
            ParityTol.Accum(1e-3), opMethod: "TaylorSoftmaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        // A non-last axis with tied maxima: the max-shift gradient belongs to the FIRST maximum along the axis only.
        var tiedIn = OpInput.From(new[]
        {
            0.5, -0.2, 0.3, 0.9,
            0.5, 0.7, 0.3, -0.4,
            0.1, 0.7, -0.6, 0.9,
        }, new[] { 3, 4 });
        var tiedGrad = OpInput.Rand(3922, new[] { 3, 4 });
        yield return new OpCase("TaylorSoftmaxBackward[3,4;axis0;tied]", "activation",
            e => e.TaylorSoftmaxBackward(tiedGrad.F(), tiedIn.F(), e.TaylorSoftmax(tiedIn.F(), 2, 0), 2, 0),
            e => e.TaylorSoftmaxBackward(tiedGrad.D(), tiedIn.D(), e.TaylorSoftmax(tiedIn.D(), 2, 0), 2, 0),
            ParityTol.Accum(1e-3), opMethod: "TaylorSoftmaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("SphericalSoftmaxBackward[4,8]", "activation",
            e => e.SphericalSoftmaxBackward(go.F(), sin.F(), e.SphericalSoftmax(sin.F(), -1), -1),
            e => e.SphericalSoftmaxBackward(go.D(), sin.D(), e.SphericalSoftmax(sin.D(), -1), -1),
            ParityTol.Accum(1e-3), opMethod: "SphericalSoftmaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    // FFT-based audio features (MFCC / wideband / mel-spectrogram).
    public static IEnumerable<OpCase> AudioSpectral()
    {
        var wave = OpInput.Rand(3800, new[] { 2, 512 }, -1, 1);
        yield return new OpCase("NativeMfccFeatures[2,512;seg4;mfcc13]", "audio",
            e => e.NativeMfccFeatures(wave.F(), 4, 13, 256), e => e.NativeMfccFeatures(wave.D(), 4, 13, 256),
            ParityTol.Accum(2e-3), opMethod: "NativeMfccFeatures");
        // FOUND (quarantined): GPU wideband-feature FFT kernel diverges massively (CPU 3 ULP vs
        // oracle, GPU ~48M ULP / 2.24 abs).
        yield return new OpCase("NativeWidebandFeatures[2,512;seg4;bins20]", "audio",
            e => e.NativeWidebandFeatures(wave.F(), 4, 20), e => e.NativeWidebandFeatures(wave.D(), 4, 20),
            ParityTol.Accum(2e-3), opMethod: "NativeWidebandFeatures");

        // Mel-spectrogram of a [1,128] signal, nFft 16, hop 8, 8 mels.
        // FOUND (quarantined): GPU emits a different frame count (120 vs CPU/oracle 136) -> STFT
        // framing/centering mismatch on the GPU path.
        var mwave = OpInput.Rand(3810, new[] { 1, 128 }, -1, 1);
        var window = OpInput.RandPositive(3811, new[] { 16 }, 0.2, 1.0);
        yield return new OpCase("MelSpectrogram[1,128;nfft16;mels8]", "audio",
            e => e.MelSpectrogram(mwave.F(), 16000, 16, 8, 8, 0f, 8000f, window.F(), true),
            e => e.MelSpectrogram(mwave.D(), 16000, 16, 8, 8, 0.0, 8000.0, window.D(), true),
            ParityTol.Accum(2e-3), opMethod: "MelSpectrogram");
    }

    // More linear-attention scans (RWKV-7, xLSTM, gated-delta-net) + scatter + interleaved complex.
    public static IEnumerable<OpCase> MoreScansComplex()
    {
        const int B = 2, S = 4, D = 6, H = 2;
        var seqShape = new[] { B, S, D };
        var gShape = new[] { B, S, H };

        // RWKV-7 delta rule: (r, kappa, kTilde, v, decayLogit, iclRate). iclRate is the paper's
        // in-context learning rate a_t and must be in (0,1) — the caller applies the sigmoid.
        var r7 = OpInput.Rand(3700, seqShape);
        var kap7 = OpInput.Rand(3701, seqShape);
        var kt7 = OpInput.Rand(3702, seqShape);
        var v7 = OpInput.Rand(3703, seqShape);
        var d7 = OpInput.Rand(3704, seqShape);
        var a7 = OpInput.Rand(3705, seqShape, 0.05, 0.95);
        yield return new OpCase("Rwkv7SequenceForward[2,4,6;h2]", "scan",
            e => e.Rwkv7SequenceForward(r7.F(), kap7.F(), kt7.F(), v7.F(), d7.F(), a7.F(), H),
            e => e.Rwkv7SequenceForward(r7.D(), kap7.D(), kt7.D(), v7.D(), d7.D(), a7.D(), H),
            ParityTol.Accum(1e-3), opMethod: "Rwkv7SequenceForward");

        var xq = OpInput.Rand(3710, seqShape);
        var xk = OpInput.Rand(3711, seqShape);
        var xv = OpInput.Rand(3712, seqShape);
        var xi = OpInput.Rand(3713, gShape, 0.0, 2.0);
        var xf = OpInput.Rand(3714, gShape, 0.0, 1.0);
        var xo = OpInput.Rand(3715, gShape, 0.0, 1.0);
        yield return new OpCase("XLstmScanForward[2,4,6;h2]", "scan",
            e => e.XLstmScanForward(xq.F(), xk.F(), xv.F(), xi.F(), xf.F(), xo.F(), H),
            e => e.XLstmScanForward(xq.D(), xk.D(), xv.D(), xi.D(), xf.D(), xo.D(), H),
            ParityTol.Accum(1e-3), opMethod: "XLstmScanForward");

        var dq = OpInput.Rand(3720, seqShape);
        var dk = OpInput.Rand(3721, seqShape);
        var dv = OpInput.Rand(3722, seqShape);
        var dalpha = OpInput.Rand(3723, gShape, 0.0, 1.0);
        var dbeta = OpInput.Rand(3724, gShape, 0.0, 1.0);
        yield return new OpCase("GatedDeltaNetScanForward[2,4,6;h2]", "scan",
            e => e.GatedDeltaNetScanForward(dq.F(), dk.F(), dv.F(), dalpha.F(), dbeta.F(), H),
            e => e.GatedDeltaNetScanForward(dq.D(), dk.D(), dv.D(), dalpha.D(), dbeta.D(), H),
            ParityTol.Accum(1e-3), opMethod: "GatedDeltaNetScanForward");

        // Scatter: flat 1-D indices applied per outer slice; values shaped [outer, L, inner].
        // Distinct permutation over axis-1 (length 6) -> deterministic, values [4,6].
        var sd = OpInput.Rand(3730, new[] { 4, 6 });
        var sv = OpInput.Rand(3731, new[] { 4, 6 });
        // Non-identity permutation so Scatter actually reorders along axis 1 (identity would pass even a
        // no-op kernel).
        var sIdx = new int[] { 5, 3, 1, 4, 2, 0 };
        yield return new OpCase("Scatter[4,6;idx6;axis1]", "index",
            e => e.Scatter(sd.F(), new Tensor<int>((int[])sIdx.Clone(), new[] { 6 }), sv.F(), 1),
            e => e.Scatter(sd.D(), new Tensor<int>((int[])sIdx.Clone(), new[] { 6 }), sv.D(), 1),
            ParityTol.Exact, opMethod: "Scatter",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // Interleaved-complex magnitude/multiply ([...,re,im] pairs in a real tensor).
        var ca = OpInput.Rand(3740, new[] { 4, 6 });
        var cb = OpInput.Rand(3741, new[] { 4, 6 });
        yield return new OpCase("TensorComplexMagnitude[4,6]", "complex",
            e => e.TensorComplexMagnitude(ca.F()), e => e.TensorComplexMagnitude(ca.D()),
            ParityTol.Accum(1e-3), opMethod: "TensorComplexMagnitude")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("TensorComplexMultiply[4,6]", "complex",
            e => e.TensorComplexMultiply(ca.F(), cb.F()), e => e.TensorComplexMultiply(ca.D(), cb.D()),
            ParityTol.Ulp(8), opMethod: "TensorComplexMultiply");
    }

    // Linear-attention / SSM / RNN sequence-scan forwards (batch=2, seq=4, dim=6).
    public static IEnumerable<OpCase> RecurrentScans()
    {
        const int B = 2, S = 4, D = 6, ST = 3, H = 2;
        var seqShape = new[] { B, S, D };

        // Mamba selective scan: x/delta [B,S,D], aLog [D,ST], b/c [B,S,ST], d [D].
        var mx = OpInput.Rand(3600, seqShape);
        var mdelta = OpInput.RandPositive(3601, seqShape, 0.1, 1.0);
        var maLog = OpInput.Rand(3602, new[] { D, ST });
        var mb = OpInput.Rand(3603, new[] { B, S, ST });
        var mc = OpInput.Rand(3604, new[] { B, S, ST });
        var md = OpInput.Rand(3605, new[] { D });
        // FOUND (GPU-unsafe): the OpenCL mamba_selective_scan_forward kernel allocates two private
        // float[256] arrays per work-item; on this device the launch errors and poisons the OpenCL
        // command queue so a LATER unrelated GPU op crashes the host process. Passes in isolation,
        // crashes the full run. Skipped before GPU execution until the kernel's private-memory use
        // is bounded to the actual stateDim.
        yield return new OpCase("MambaSelectiveScanForward[2,4,6]", "scan",
            e => e.MambaSelectiveScanForward(mx.F(), mdelta.F(), maLog.F(), mb.F(), mc.F(), md.F()),
            e => e.MambaSelectiveScanForward(mx.D(), mdelta.D(), maLog.D(), mb.D(), mc.D(), md.D()),
            ParityTol.Accum(1e-3), opMethod: "MambaSelectiveScanForward");
        // Grouped complex diagonal SSM: input [B,S,G,W], A [G,ST], B [G,ST,W], C [G,W,ST], D [G,W].
        const int G = 2, W = 3;
        var cx = OpInput.Rand(3670, new[] { B, S, G, W });
        var car = OpInput.Rand(3671, new[] { G, ST });
        var cai = OpInput.Rand(3672, new[] { G, ST });
        var cbr = OpInput.Rand(3673, new[] { G, ST, W });
        var cbi = OpInput.Rand(3674, new[] { G, ST, W });
        var ccr = OpInput.Rand(3675, new[] { G, W, ST });
        var cci = OpInput.Rand(3676, new[] { G, W, ST });
        var cd = OpInput.Rand(3677, new[] { G, W });
        yield return new OpCase("ComplexDiagonalSsmScanForward[2,4,2,3]", "scan",
            e => e.ComplexDiagonalSsmScanForward(cx.F(), car.F(), cai.F(), cbr.F(), cbi.F(), ccr.F(), cci.F(), cd.F()),
            e => e.ComplexDiagonalSsmScanForward(cx.D(), car.D(), cai.D(), cbr.D(), cbi.D(), ccr.D(), cci.D(), cd.D()),
            ParityTol.Accum(1e-3), opMethod: "ComplexDiagonalSsmScanForward");
        // Mesa test-time-training scan: q/k/v [B,S,D], initial weights [H,D/H,D/H].
        var mesaQ = OpInput.Rand(3680, seqShape);
        var mesaK = OpInput.Rand(3681, seqShape);
        var mesaV = OpInput.Rand(3682, seqShape);
        var mesaW = OpInput.Rand(3683, new[] { H, D / H, D / H });
        yield return new OpCase("MesaScanForward[2,4,6;h2]", "scan",
            e => e.MesaScanForward(mesaQ.F(), mesaK.F(), mesaV.F(), mesaW.F(), 0.7f, H),
            e => e.MesaScanForward(mesaQ.D(), mesaK.D(), mesaV.D(), mesaW.D(), 0.7, H),
            ParityTol.Accum(2e-3), opMethod: "MesaScanForward");
        // Sparse expert routing: mask selects experts while the other tensors carry expert-local SSM state.
        const int E = 3;
        // RandPositive(0.0, 1.0) never yields a zero, so every token was routed to
        // every expert and the inactive-expert branch - h[s] = 0 * (A*h + Bx), the
        // branch this change adds - was never exercised by parity. Zero one expert
        // per timestep in a fixed pattern so both branches are covered.
        var routedMaskData = new double[B * S * E];
        for (int b = 0; b < B; b++)
            for (int s = 0; s < S; s++)
                for (int e = 0; e < E; e++)
                    routedMaskData[((b * S) + s) * E + e] =
                        (s + e) % E == 0 ? 0.0 : 0.25 + (0.25 * ((s + e) % E));
        var routedMask = OpInput.FixedFrom(routedMaskData, new[] { B, S, E });
        var routedA = OpInput.Rand(3691, new[] { E, ST }, 0.1, 0.8);
        var routedB = OpInput.Rand(3692, new[] { E, ST, D });
        var routedC = OpInput.Rand(3693, new[] { E, D, ST });
        var routedSkip = OpInput.Rand(3694, new[] { E, D });
        yield return new OpCase("RoutedDiagonalSsmScanForward[2,4,6;e3]", "scan",
            e => e.RoutedDiagonalSsmScanForward(mx.F(), routedMask.F(), routedA.F(), routedB.F(), routedC.F(), routedSkip.F()),
            e => e.RoutedDiagonalSsmScanForward(mx.D(), routedMask.D(), routedA.D(), routedB.D(), routedC.D(), routedSkip.D()),
            ParityTol.Accum(1e-3), opMethod: "RoutedDiagonalSsmScanForward");
        // Mamba2 SSD: delta [B,S,H], aLog/D per-head [H], shared B/C [B,S,ST].
        var m2delta = OpInput.RandPositive(3606, new[] { B, S, H }, 0.1, 1.0);
        var m2aLog = OpInput.Rand(3607, new[] { H });
        var m2d = OpInput.Rand(3608, new[] { H });
        yield return new OpCase("Mamba2SsdScanForward[2,4,6;h2]", "scan",
            e => e.Mamba2SsdScanForward(mx.F(), m2delta.F(), m2aLog.F(), mb.F(), mc.F(), m2d.F(), H),
            e => e.Mamba2SsdScanForward(mx.D(), m2delta.D(), m2aLog.D(), mb.D(), mc.D(), m2d.D(), H),
            ParityTol.Accum(1e-3), opMethod: "Mamba2SsdScanForward");

        // GLA: q/k/v [B,S,D], gate [B,S,H] in (0,1).
        var gq = OpInput.Rand(3610, seqShape);
        var gk = OpInput.Rand(3611, seqShape);
        var gv = OpInput.Rand(3612, seqShape);
        var gg = OpInput.Rand(3613, new[] { B, S, H }, 0.0, 1.0);
        yield return new OpCase("GlaScanForward[2,4,6;h2]", "scan",
            e => e.GlaScanForward(gq.F(), gk.F(), gv.F(), gg.F(), H),
            e => e.GlaScanForward(gq.D(), gk.D(), gv.D(), gg.D(), H),
            ParityTol.Accum(1e-3), opMethod: "GlaScanForward");

        // RWKV-4 WKV: r/k/v [B,S,D], timeDecay/timeFirst [D].
        var rr = OpInput.Rand(3620, seqShape);
        var rk = OpInput.Rand(3621, seqShape);
        var rv = OpInput.Rand(3622, seqShape);
        var td = OpInput.Rand(3623, new[] { D }, 0.1, 0.9);
        var tf = OpInput.Rand(3624, new[] { D }, 0.1, 0.9);
        yield return new OpCase("Rwkv4WkvForward[2,4,6]", "scan",
            e => e.Rwkv4WkvForward(rr.F(), rk.F(), rv.F(), td.F(), tf.F()),
            e => e.Rwkv4WkvForward(rr.D(), rk.D(), rv.D(), td.D(), tf.D()),
            ParityTol.Accum(1e-3), opMethod: "Rwkv4WkvForward");

        // RG-LRU: value [B,S,D], recGate/inpGate [B,S,D] in (0,1), decay [D] in (0,1).
        var lv = OpInput.Rand(3630, seqShape);
        var lrg = OpInput.Rand(3631, seqShape, 0.0, 1.0);
        var lig = OpInput.Rand(3632, seqShape, 0.0, 1.0);
        var ldec = OpInput.Rand(3633, new[] { D }, 0.5, 0.95);
        yield return new OpCase("RgLruScanForward[2,4,6]", "scan",
            e => e.RgLruScanForward(lv.F(), lrg.F(), lig.F(), ldec.F()),
            e => e.RgLruScanForward(lv.D(), lrg.D(), lig.D(), ldec.D()),
            ParityTol.Accum(1e-3), opMethod: "RgLruScanForward");

        // GRU sequence (#1568): input [B,S,inF=8], wIh [3*hid,inF], wHh [3*hid,hid], hid=4, both biases; the reset gate
        // after the recurrent sum (PyTorch) and before the recurrent product (Cho et al., Keras reset_after=False).
        var gruIn = OpInput.Rand(3650, new[] { B, S, 8 });
        var gruH0 = OpInput.Rand(3651, new[] { B, 4 });
        var gruWIh = OpInput.Rand(3652, new[] { 12, 8 });
        var gruWHh = OpInput.Rand(3653, new[] { 12, 4 });
        var gruBIh = OpInput.Rand(3654, new[] { 12 });
        var gruBHh = OpInput.Rand(3655, new[] { 12 });
        yield return new OpCase("GruSequenceForward[2,4,8;hid4]", "scan",
            e => e.GruSequenceForward(gruIn.F(), gruH0.F(), gruWIh.F(), gruWHh.F(), gruBIh.F(), gruBHh.F(), false),
            e => e.GruSequenceForward(gruIn.D(), gruH0.D(), gruWIh.D(), gruWHh.D(), gruBIh.D(), gruBHh.D(), false),
            ParityTol.Accum(1e-3), opMethod: "GruSequenceForward")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("GruSequenceForwardResetBefore[2,4,8;hid4;seq]", "scan",
            e => e.GruSequenceForward(gruIn.F(), gruH0.F(), gruWIh.F(), gruWHh.F(), gruBIh.F(), gruBHh.F(), true, false),
            e => e.GruSequenceForward(gruIn.D(), gruH0.D(), gruWIh.D(), gruWHh.D(), gruBIh.D(), gruBHh.D(), true, false),
            ParityTol.Accum(1e-3), opMethod: "GruSequenceForward")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("GruSequenceForwardState[2,4,8;hid4]", "scan",
            e => e.GruSequenceForward(gruIn.F(), null, gruWIh.F(), gruWHh.F(), null, null, out _, true),
            e => e.GruSequenceForward(gruIn.D(), null, gruWIh.D(), gruWHh.D(), null, null, out _, true),
            ParityTol.Accum(1e-3), opMethod: "GruSequenceForward")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.Required,
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                var output = e.GruSequenceForward(gruIn.F(), null, gruWIh.F(), gruWHh.F(), null, null, out var finalHidden, true);
                return new[] { output, finalHidden };
            },
            RunDoubleOutputs = e =>
            {
                var output = e.GruSequenceForward(gruIn.D(), null, gruWIh.D(), gruWHh.D(), null, null, out var finalHidden, true);
                return new[] { output, finalHidden };
            },
        };

        // LSTM sequence: input [B,S,inF=8], wIh [4*hid,inF], wHh [4*hid,hid], hid=4.
        var lstmIn = OpInput.Rand(3640, new[] { B, S, 8 });
        var wIh = OpInput.Rand(3641, new[] { 16, 8 });
        var wHh = OpInput.Rand(3642, new[] { 16, 4 });
        yield return new OpCase("LstmSequenceForward[2,4,8;hid4]", "scan",
            e => e.LstmSequenceForward(lstmIn.F(), null, null, wIh.F(), wHh.F(), null, null, false),
            e => e.LstmSequenceForward(lstmIn.D(), null, null, wIh.D(), wHh.D(), null, null, false),
            ParityTol.Accum(1e-3), opMethod: "LstmSequenceForward")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        yield return new OpCase("LstmSequenceForwardState[2,4,8;hid4]", "scan",
            e => e.LstmSequenceForward(lstmIn.F(), null, null, wIh.F(), wHh.F(), null, null, out _, out _, true),
            e => e.LstmSequenceForward(lstmIn.D(), null, null, wIh.D(), wHh.D(), null, null, out _, out _, true),
            ParityTol.Accum(1e-3), opMethod: "LstmSequenceForward")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.Required,
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                var output = e.LstmSequenceForward(lstmIn.F(), null, null, wIh.F(), wHh.F(), null, null, out var finalHidden, out var finalCell, true);
                return new[] { output, finalHidden, finalCell };
            },
            RunDoubleOutputs = e =>
            {
                var output = e.LstmSequenceForward(lstmIn.D(), null, null, wIh.D(), wHh.D(), null, null, out var finalHidden, out var finalCell, true);
                return new[] { output, finalHidden, finalCell };
            }
        };
    }

    // Scaled-dot-product attention, scatter-max (all outputs covered), unique.
    public static IEnumerable<OpCase> SdpaScatterUnique()
    {
        // SDPA expects 4D q/k/v [batch, heads, seq, d_k].
        var q = OpInput.Rand(3500, new[] { 1, 2, 4, 8 });
        var k = OpInput.Rand(3501, new[] { 1, 2, 4, 8 });
        var val = OpInput.Rand(3502, new[] { 1, 2, 4, 8 });
        yield return new OpCase("ScaledDotProductAttention[4,8]", "attention",
            e => e.ScaledDotProductAttention(q.F(), k.F(), val.F(), null, null, out _),
            e => e.ScaledDotProductAttention(q.D(), k.D(), val.D(), null, null, out _),
            ParityTol.Accum(1e-3), opMethod: "ScaledDotProductAttention")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.Required,
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                var output = e.ScaledDotProductAttention(q.F(), k.F(), val.F(), null, null, out var weights);
                return new[] { output, weights };
            },
            RunDoubleOutputs = e =>
            {
                var output = e.ScaledDotProductAttention(q.D(), k.D(), val.D(), null, null, out var weights);
                return new[] { output, weights };
            }
        };

        bool[] maskData =
        [
            true, false, true, true,
            true, true, false, true,
            false, true, true, false,
            true, false, true, true,
            false, true, true, true,
            true, true, false, false,
            true, false, true, false,
            false, true, true, true
        ];
        yield return new OpCase("ScaledDotProductAttentionMasked[1,2,4,8]", "attention",
            e => e.ScaledDotProductAttention(q.F(), k.F(), val.F(),
                new Tensor<bool>((bool[])maskData.Clone(), new[] { 1, 2, 4, 4 }), null, out _),
            e => e.ScaledDotProductAttention(q.D(), k.D(), val.D(),
                new Tensor<bool>((bool[])maskData.Clone(), new[] { 1, 2, 4, 4 }), null, out _),
            ParityTol.Accum(1e-3), opMethod: "ScaledDotProductAttention",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.ScaledDotProductAttention_Tensor_T_Tensor_T_Tensor_T_Tensor_Boolean_Nullable_Double_Out_Tensor_T_Double);

        // #889: the weightless fused attention (FlashAttention-2 on the CPU float path), with a mask, causality and a
        // soft-cap, against the same function on the reference engine.
        yield return new OpCase("ScaledDotProductAttentionFused[1,2,4,8;mask,causal,softcap]", "attention",
            e => e.ScaledDotProductAttention(q.F(), k.F(), val.F(),
                new Tensor<bool>((bool[])maskData.Clone(), new[] { 1, 2, 4, 4 }), null, isCausal: true, softcap: 4.0),
            e => e.ScaledDotProductAttention(q.D(), k.D(), val.D(),
                new Tensor<bool>((bool[])maskData.Clone(), new[] { 1, 2, 4, 4 }), null, isCausal: true, softcap: 4.0),
            ParityTol.Accum(1e-3), opMethod: "ScaledDotProductAttention",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.ScaledDotProductAttention_Tensor_T_Tensor_T_Tensor_T_Tensor_Boolean_Nullable_Double_Boolean_Double);

        // ScatterMax: every output index covered (0..3) so no empty-group -inf; max is deterministic.
        var smSrc = OpInput.Rand(3510, new[] { 6 });
        var smIdx = new int[] { 0, 1, 2, 3, 0, 1 };
        yield return new OpCase("ScatterMax[6->4]", "index",
            e => e.ScatterMax(smSrc.F(), new Tensor<int>((int[])smIdx.Clone(), new[] { 6 }), out _, 0, 4),
            e => e.ScatterMax(smSrc.D(), new Tensor<int>((int[])smIdx.Clone(), new[] { 6 }), out _, 0, 4),
            ParityTol.Exact, opMethod: "ScatterMax",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousOutput,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // Unique (sorted): NON-consecutive repeats must collapse. Deterministic input with dupes
        // [3,1,2,1,3,2,4,1,5,2,3,4] -> sorted-unique [1,2,3,4,5] (length 5, not the input's 12).
        var uniq = OpInput.From(new double[] { 3, 1, 2, 1, 3, 2, 4, 1, 5, 2, 3, 4 }, new[] { 12 });
        yield return new OpCase("TensorUnique[12;dupes]", "index",
            e => e.TensorUnique(uniq.F(), true), e => e.TensorUnique(uniq.D(), true),
            ParityTol.Exact, opMethod: "TensorUnique")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.DataDependentOutputShape,
            GpuReadbackContract = GpuReadbackContract.DynamicResultShape
        };
    }

    // Gather/scatter with explicit int indices + max-pool-with-indices.
    public static IEnumerable<OpCase> GatherScatterPool()
    {
        var src = OpInput.Rand(3400, new[] { 4, 6 });
        // Per-row distinct column indices (axis 1) so scatter is order-independent/deterministic.
        var gIdx = new int[] { 0, 2, 4, 1, 3, 5, 0, 2, 5, 1, 3, 4 };
        yield return new OpCase("Gather[4,6;idx4,3;axis1]", "index",
            e => e.Gather(src.F(), new Tensor<int>((int[])gIdx.Clone(), new[] { 4, 3 }), 1),
            e => e.Gather(src.D(), new Tensor<int>((int[])gIdx.Clone(), new[] { 4, 3 }), 1),
            ParityTol.Exact, opMethod: "Gather",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        // Axis-0 row gather (1-D indices) — exercises the dedicated GPU gather_kernel path.
        var g0Idx = new int[] { 3, 0, 2, 0, 1 };
        yield return new OpCase("Gather[4,6;idx5;axis0]", "index",
            e => e.Gather(src.F(), new Tensor<int>((int[])g0Idx.Clone(), new[] { 5 }), 0),
            e => e.Gather(src.D(), new Tensor<int>((int[])g0Idx.Clone(), new[] { 5 }), 0),
            ParityTol.Exact, opMethod: "Gather",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        var dest = OpInput.Rand(3410, new[] { 4, 6 });
        var upd = OpInput.Rand(3411, new[] { 4, 3 });
        yield return new OpCase("TensorScatter[4,6;idx4,3;axis1]", "index",
            e => e.TensorScatter(dest.F(), new Tensor<int>((int[])gIdx.Clone(), new[] { 4, 3 }), upd.F(), 1),
            e => e.TensorScatter(dest.D(), new Tensor<int>((int[])gIdx.Clone(), new[] { 4, 3 }), upd.D(), 1),
            ParityTol.Exact, opMethod: "TensorScatter",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);
        // index_add semantics: 1-D indices select rows (axis 0); distinct rows -> deterministic.
        var addUpd = OpInput.Rand(3412, new[] { 3, 6 });
        var addIdx = new int[] { 0, 2, 3 };
        yield return new OpCase("TensorScatterAdd[4,6;idx3;axis0]", "index",
            e => e.TensorScatterAdd(dest.F(), new Tensor<int>((int[])addIdx.Clone(), new[] { 3 }), addUpd.F(), 0),
            e => e.TensorScatterAdd(dest.D(), new Tensor<int>((int[])addIdx.Clone(), new[] { 3 }), addUpd.D(), 0),
            ParityTol.Ulp(4), opMethod: "TensorScatterAdd",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        var selIdx = new int[] { 0, 2, 3 };
        yield return new OpCase("TensorIndexSelectDiff[4,6;idx3;axis0]", "index",
            e => e.TensorIndexSelectDiff(src.F(), new Tensor<int>((int[])selIdx.Clone(), new[] { 3 }), 0),
            e => e.TensorIndexSelectDiff(src.D(), new Tensor<int>((int[])selIdx.Clone(), new[] { 3 }), 0),
            ParityTol.Exact, opMethod: "TensorIndexSelectDiff",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("TensorIndexSelectDiff[4,6;idx3;axis1]", "index",
            e => e.TensorIndexSelectDiff(src.F(), new Tensor<int>((int[])selIdx.Clone(), new[] { 3 }), 1),
            e => e.TensorIndexSelectDiff(src.D(), new Tensor<int>((int[])selIdx.Clone(), new[] { 3 }), 1),
            ParityTol.Exact, opMethod: "TensorIndexSelectDiff",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        var poolIn = OpInput.Rand(3420, new[] { 1, 2, 8, 8 });
        yield return new OpCase("MaxPool2DWithIndices[1,2,8,8;2x2]", "pool",
            e => e.MaxPool2DWithIndices(poolIn.F(), new[] { 2, 2 }, new[] { 2, 2 }, out _),
            e => e.MaxPool2DWithIndices(poolIn.D(), new[] { 2, 2 }, new[] { 2, 2 }, out _),
            ParityTol.Exact, opMethod: "MaxPool2DWithIndices")
        {
            GpuReadbackContract = GpuReadbackContract.LegacyHostOutput
        };
        yield return new OpCase("MaxPool2DWithTensorIndices[1,2,8,8;2x2]", "pool",
            e => e.MaxPool2DWithTensorIndices(poolIn.F(), new[] { 2, 2 }, new[] { 2, 2 }, out _),
            e => e.MaxPool2DWithTensorIndices(poolIn.D(), new[] { 2, 2 }, new[] { 2, 2 }, out _),
            ParityTol.Exact, opMethod: "MaxPool2DWithTensorIndices",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousOutput);
    }

    // Fused conv2d/3d/transpose, convT3d backward, mel filterbank, MLP forward.
    public static IEnumerable<OpCase> FusedConvMlp()
    {
        // FusedConv2D: input [1,2,8,8], kernel [3,2,3,3], bias [3], stride1 pad1 -> [1,3,8,8].
        var c2In = OpInput.Rand(3300, new[] { 1, 2, 8, 8 });
        var c2K = OpInput.Rand(3301, new[] { 3, 2, 3, 3 });
        var c2B = OpInput.Rand(3302, new[] { 3 });
        yield return new OpCase("FusedConv2D[1,2,8,8;k3,2,3,3]", "conv",
            e => e.FusedConv2D(c2In.F(), c2K.F(), c2B.F(), 1, 1, 1, 1, 1, 1, FusedActivationType.None),
            e => e.FusedConv2D(c2In.D(), c2K.D(), c2B.D(), 1, 1, 1, 1, 1, 1, FusedActivationType.None),
            ParityTol.Accum(1e-3), opMethod: "FusedConv2D");

        // FusedConv2DBatchNorm (#1432): the same convolution with inference batch norm folded in, then ReLU.
        var bnGamma = OpInput.Rand(3303, new[] { 3 }, 0.5, 1.5);
        var bnBeta = OpInput.Rand(3304, new[] { 3 });
        var bnMean = OpInput.Rand(3305, new[] { 3 });
        var bnVar = OpInput.Rand(3306, new[] { 3 }, 0.1, 2.0);
        yield return new OpCase("FusedConv2DBatchNorm[1,2,8,8;k3,2,3,3;relu]", "conv",
            e => e.FusedConv2DBatchNorm(c2In.F(), c2K.F(), c2B.F(), bnGamma.F(), bnBeta.F(), bnMean.F(), bnVar.F(), 1e-5,
                1, 1, 1, 1, 1, 1, FusedActivationType.ReLU),
            e => e.FusedConv2DBatchNorm(c2In.D(), c2K.D(), c2B.D(), bnGamma.D(), bnBeta.D(), bnMean.D(), bnVar.D(), 1e-5,
                1, 1, 1, 1, 1, 1, FusedActivationType.ReLU),
            ParityTol.Accum(1e-3), opMethod: "FusedConv2DBatchNorm");

        // FusedConv3D: input [1,2,4,4,4], kernel [3,2,2,2,2], bias [3], stride1 pad0 -> [1,3,3,3,3].
        var c3In = OpInput.Rand(3310, new[] { 1, 2, 4, 4, 4 });
        var c3K = OpInput.Rand(3311, new[] { 3, 2, 2, 2, 2 });
        var c3B = OpInput.Rand(3312, new[] { 3 });
        yield return new OpCase("FusedConv3D[1,2,4,4,4;k3,2,2,2,2]", "conv",
            e => e.FusedConv3D(c3In.F(), c3K.F(), c3B.F(), 1, 1, 1, 0, 0, 0, 1, 1, 1, FusedActivationType.None),
            e => e.FusedConv3D(c3In.D(), c3K.D(), c3B.D(), 1, 1, 1, 0, 0, 0, 1, 1, 1, FusedActivationType.None),
            ParityTol.Accum(1e-3), opMethod: "FusedConv3D");

        // FusedConvTranspose2D: input [1,2,4,4], kernel [2,3,2,2], stride2 -> [1,3,8,8].
        var ctIn = OpInput.Rand(3320, new[] { 1, 2, 4, 4 });
        var ctK = OpInput.Rand(3321, new[] { 2, 3, 2, 2 });
        var ctB = OpInput.Rand(3322, new[] { 3 });
        yield return new OpCase("FusedConvTranspose2D[1,2,4,4;k2,3,2,2]", "conv",
            e => e.FusedConvTranspose2D(ctIn.F(), ctK.F(), ctB.F(), 2, 2, 0, 0, 0, 0, FusedActivationType.None),
            e => e.FusedConvTranspose2D(ctIn.D(), ctK.D(), ctB.D(), 2, 2, 0, 0, 0, 0, FusedActivationType.None),
            ParityTol.Accum(1e-3), opMethod: "FusedConvTranspose2D");

        // ConvTranspose3D backward: convT3d input [1,2,2,2,2] kernel [2,3,2,2,2] stride2 -> [1,3,4,4,4].
        var t3Go = OpInput.Rand(3330, new[] { 1, 3, 4, 4, 4 });
        var t3In = OpInput.Rand(3331, new[] { 1, 2, 2, 2, 2 });
        var t3K = OpInput.Rand(3332, new[] { 2, 3, 2, 2, 2 });
        yield return new OpCase("ConvTranspose3DBackwardInput[go1,3,4,4,4;k2,3,2,2,2]", "conv",
            e => e.ConvTranspose3DBackwardInput(t3Go.F(), t3K.F(), new[] { 1, 2, 2, 2, 2 }, new[] { 2, 2, 2 }, new[] { 0, 0, 0 }),
            e => e.ConvTranspose3DBackwardInput(t3Go.D(), t3K.D(), new[] { 1, 2, 2, 2, 2 }, new[] { 2, 2, 2 }, new[] { 0, 0, 0 }),
            ParityTol.Accum(1e-3), opMethod: "ConvTranspose3DBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("ConvTranspose3DBackwardKernel[go1,3,4,4,4;in1,2,2,2,2]", "conv",
            e => e.ConvTranspose3DBackwardKernel(t3Go.F(), t3In.F(), new[] { 2, 3, 2, 2, 2 }, new[] { 2, 2, 2 }, new[] { 0, 0, 0 }),
            e => e.ConvTranspose3DBackwardKernel(t3Go.D(), t3In.D(), new[] { 2, 3, 2, 2, 2 }, new[] { 2, 2, 2 }, new[] { 0, 0, 0 }),
            ParityTol.Accum(1e-3), opMethod: "ConvTranspose3DBackwardKernel", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Mel filterbank (no tensor input) — deterministic triangular filters.
        yield return new OpCase("CreateMelFilterbank[8,16]", "audio",
            e => e.CreateMelFilterbank<float>(8, 16, 16000, 0f, 8000f),
            e => e.CreateMelFilterbank<double>(8, 16, 16000, 0.0, 8000.0),
            ParityTol.Accum(1e-3), opMethod: "CreateMelFilterbank",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        // MLP forward: input [4,8] -> [8,16] -> [16,6], no bias, None activations.
        var mlpIn = OpInput.Rand(3340, new[] { 4, 8 });
        var w1 = OpInput.Rand(3341, new[] { 8, 16 });
        var w2 = OpInput.Rand(3342, new[] { 16, 6 });
        yield return new OpCase("MlpForward[4,8;8,16;16,6]", "matmul",
            e => e.MlpForward(mlpIn.F(), new[] { w1.F(), w2.F() }, new Tensor<float>?[] { null, null }, FusedActivationType.None, FusedActivationType.None),
            e => e.MlpForward(mlpIn.D(), new[] { w1.D(), w2.D() }, new Tensor<double>?[] { null, null }, FusedActivationType.None, FusedActivationType.None),
            ParityTol.Accum(1e-3), opMethod: "MlpForward")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
    }

    // Assorted Tensor* math: leaky-relu, power, inner/outer, expand, CIoU loss, upsample, tri-mask, zeta.
    public static IEnumerable<OpCase> TensorMathBatch()
    {
        var a = OpInput.Rand(3200, new[] { 4, 6 });
        var b = OpInput.Rand(3201, new[] { 4, 6 });
        yield return new OpCase("TensorLeakyReLU[4,6;0.01]", "activation",
            e => e.TensorLeakyReLU(a.F(), 0.01f), e => e.TensorLeakyReLU(a.D(), 0.01),
            ParityTol.Ulp(2), opMethod: "TensorLeakyReLU");
        // Evaluation RReLU is deterministic: negatives are scaled by the slope range's midpoint. Training draws its
        // slopes from each backend's own random stream, so it has no cross-backend reference.
        yield return new OpCase("TensorRrelu[4,6;eval]", "activation",
            e => e.TensorRrelu(a.F(), 0.125, 0.25), e => e.TensorRrelu(a.D(), 0.125, 0.25),
            ParityTol.Ulp(2), opMethod: "TensorRrelu");
        yield return new OpCase("TensorPower[4,6;^2]", "elementwise",
            e => e.TensorPower(a.F(), 2f), e => e.TensorPower(a.D(), 2.0),
            ParityTol.Exact, opMethod: "TensorPower");
        yield return new OpCase("TensorInner[4,6;4,6]", "matmul",
            e => e.TensorInner(a.F(), b.F()), e => e.TensorInner(a.D(), b.D()),
            ParityTol.Accum(1e-3), opMethod: "TensorInner");

        var u = OpInput.Rand(3210, new[] { 4 });
        var v = OpInput.Rand(3211, new[] { 6 });
        yield return new OpCase("TensorOuterProduct[4;6]", "matmul",
            e => e.TensorOuterProduct(u.F(), v.F()), e => e.TensorOuterProduct(u.D(), v.D()),
            ParityTol.Ulp(4), opMethod: "TensorOuterProduct")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        var row = OpInput.Rand(3220, new[] { 1, 6 });
        var like = OpInput.Rand(3221, new[] { 4, 6 });
        yield return new OpCase("TensorExpandAs[1,6->4,6]", "shape",
            e => e.TensorExpandAs(row.F(), like.F()), e => e.TensorExpandAs(row.D(), like.D()),
            ParityTol.Exact, opMethod: "TensorExpandAs");

        // CIoU loss between predicted/target boxes [3,4] in XYXY.
        var pb = OpInput.From(new double[] { 0, 0, 2, 2, 1, 1, 3, 4, 0, 1, 4, 3 }, new[] { 3, 4 });
        var tb = OpInput.From(new double[] { 0, 0, 2, 3, 1, 0, 3, 3, 0, 0, 3, 3 }, new[] { 3, 4 });
        yield return new OpCase("TensorCIoULoss[3,4;3,4]", "loss",
            e => e.TensorCIoULoss(pb.F(), tb.F()), e => e.TensorCIoULoss(pb.D(), tb.D()),
            ParityTol.Accum(1e-3), opMethod: "TensorCIoULoss");

        // FIXED (#775): the GPU was actually RIGHT — CpuEngine left the bilinear fractional weight
        // unclamped at the top/left edge (srcH<0 for align_corners=False), extrapolating
        // (1.25*in[0]-0.25*in[1]); PyTorch + the GPU clamp the source coord (weight 0). Clamped the
        // CPU weights to >= 0 so both engines match PyTorch.
        var upIn = OpInput.Rand(3230, new[] { 1, 2, 4, 4 });
        yield return new OpCase("TensorUpsampleBilinear[1,2,4,4->8,8]", "resize",
            e => e.TensorUpsampleBilinear(upIn.F(), new[] { 8, 8 }), e => e.TensorUpsampleBilinear(upIn.D(), new[] { 8, 8 }),
            ParityTol.Accum(1e-3), opMethod: "TensorUpsampleBilinear");

        yield return new OpCase("TensorTriangularMask[4;lower]", "shape",
            e => e.TensorTriangularMask<float>(4, false, 0), e => e.TensorTriangularMask<double>(4, false, 0),
            ParityTol.Exact, opMethod: "TensorTriangularMask",
            graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        // Hurwitz zeta zeta(x,q), x>1, q>0.
        var zx = OpInput.Rand(3240, new[] { 3, 4 }, 2.0, 4.0);
        var zq = OpInput.Rand(3241, new[] { 3, 4 }, 0.5, 3.0);
        yield return new OpCase("TensorZeta[3,4]", "special",
            e => e.TensorZeta(zx.F(), zq.F()), e => e.TensorZeta(zx.D(), zq.D()),
            ParityTol.Accum(1e-3), opMethod: "TensorZeta");
    }

    // Complex-input ops that return a REAL tensor (magnitude/phase family).
    public static IEnumerable<OpCase> ComplexReal()
    {
        var re = OpInput.Rand(3100, new[] { 4, 6 });
        var im = OpInput.Rand(3101, new[] { 4, 6 });
        yield return new OpCase("NativeComplexMagnitude[4,6]", "complex",
            e => e.NativeComplexMagnitude(re.CF(im)), e => e.NativeComplexMagnitude(re.CD(im)),
            ParityTol.Accum(1e-3), opMethod: "NativeComplexMagnitude",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("NativeComplexMagnitudeSquared[4,6]", "complex",
            e => e.NativeComplexMagnitudeSquared(re.CF(im)), e => e.NativeComplexMagnitudeSquared(re.CD(im)),
            ParityTol.Ulp(8), opMethod: "NativeComplexMagnitudeSquared",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("NativeComplexPhase[4,6]", "complex",
            e => e.NativeComplexPhase(re.CF(im)), e => e.NativeComplexPhase(re.CD(im)),
            ParityTol.Accum(1e-3), opMethod: "NativeComplexPhase",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // Zero-imaginary values, the case GLSL's atan(y, x) leaves undefined: a Vulkan driver returned -pi/2 for
        // atan(0, 0), so the phase of a zero complex value (e.g. an entry NativeComplexTopK drops) was -pi/2, not 0.
        // atan2(+-0, +0) = +-0 and atan2(+-0, -0 or negative) = +-pi. The -0 real parts are the case the CPU's
        // vectorised path resolved as +-0 (its quadrant test was re < 0) while its scalar tail and Math.Atan2 gave +-pi.
        var zeroRe = OpInput.From(new[]
        {
            0.0, 0.0, -0.0, -0.0, 0.0, 0.0,
            0.0, 1.5, -1.5, -0.25, 2.0, 0.0,
            -0.0, -3.0, 0.75, 0.0, 0.0, -1.0,
            0.0, 0.5, -0.5, -0.0, -2.0, 0.0
        }, new[] { 4, 6 });
        var zeroIm = OpInput.From(new[]
        {
            0.0, -0.0, 0.0, 0.0, -0.0, 0.0,
            1.0, 0.0, 0.0, -0.0, -0.0, -1.0,
            0.0, -0.0, 0.0, 0.0, 0.5, 0.0,
            -0.0, 0.25, -0.75, 0.0, 0.0, 0.0
        }, new[] { 4, 6 });
        yield return new OpCase("NativeComplexPhase[4,6;zero-imaginary]", "complex",
            e => e.NativeComplexPhase(zeroRe.CF(zeroIm)), e => e.NativeComplexPhase(zeroRe.CD(zeroIm)),
            ParityTol.Accum(1e-3), opMethod: "NativeComplexPhase",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput)
        {
            // atan2(-0, x >= +0) is -0: the tolerance alone would accept +0.
            ChecksSignedZeros = true,
        };
    }

    // Scalar-minus-tensor, add-scaled, at-least-Nd shape promotion, N-d pad.
    public static IEnumerable<OpCase> ScalarShapePad()
    {
        var a = OpInput.Rand(3000, new[] { 4, 6 });
        var b = OpInput.Rand(3001, new[] { 4, 6 });
        yield return new OpCase("ScalarMinusTensor[2-;4,6]", "elementwise",
            e => e.ScalarMinusTensor(2f, a.F()), e => e.ScalarMinusTensor(2.0, a.D()),
            ParityTol.Exact, opMethod: "ScalarMinusTensor");
        yield return new OpCase("TensorAddScaled[4,6;0.3,-1.7]", "elementwise",
            e => e.TensorAddScaled(a.F(), b.F(), 0.3f, -1.7f), e => e.TensorAddScaled(a.D(), b.D(), 0.3, -1.7),
            ParityTol.Exact, opMethod: "TensorAddScaled");

        var v = OpInput.Rand(3010, new[] { 4 });
        yield return new OpCase("TensorAtLeast1D[4]", "shape",
            e => e.TensorAtLeast1D(v.F()), e => e.TensorAtLeast1D(v.D()), ParityTol.Exact, opMethod: "TensorAtLeast1D") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        yield return new OpCase("TensorAtLeast2D[4]", "shape",
            e => e.TensorAtLeast2D(v.F()), e => e.TensorAtLeast2D(v.D()), ParityTol.Exact, opMethod: "TensorAtLeast2D") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        yield return new OpCase("TensorAtLeast3D[4]", "shape",
            e => e.TensorAtLeast3D(v.F()), e => e.TensorAtLeast3D(v.D()), ParityTol.Exact, opMethod: "TensorAtLeast3D") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };

        var padIn = OpInput.Rand(3020, new[] { 2, 4 });
        yield return new OpCase("PadNd[2,4;1,1,1,1;constant]", "pad",
            e => e.PadNd(padIn.F(), new[] { 1, 1, 1, 1 }, PadMode.Constant, 0f),
            e => e.PadNd(padIn.D(), new[] { 1, 1, 1, 1 }, PadMode.Constant, 0.0),
            ParityTol.Exact, opMethod: "PadNd");
        yield return new OpCase("PadNd[2,4;1,1,1,1;reflect]", "pad",
            e => e.PadNd(padIn.F(), new[] { 1, 1, 1, 1 }, PadMode.Reflect, 0f),
            e => e.PadNd(padIn.D(), new[] { 1, 1, 1, 1 }, PadMode.Reflect, 0.0),
            ParityTol.Exact, opMethod: "PadNd");
    }

    // Attention forward paths + fused batchnorm (eval) + mu-law encoding.
    public static IEnumerable<OpCase> AttentionFused()
    {
        // FlashAttention: q/k/v [batch, heads, seq, headDim] = [1,2,4,8].
        var fq = OpInput.Rand(2900, new[] { 1, 2, 4, 8 });
        var fk = OpInput.Rand(2901, new[] { 1, 2, 4, 8 });
        var fv = OpInput.Rand(2902, new[] { 1, 2, 4, 8 });
        yield return new OpCase("FlashAttention[1,2,4,8]", "attention",
            e => e.FlashAttention(fq.F(), fk.F(), fv.F(), null, false, out _, null),
            e => e.FlashAttention(fq.D(), fk.D(), fv.D(), null, false, out _, null),
            ParityTol.Accum(1e-3), opMethod: "FlashAttention")
        {
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                var output = e.FlashAttention(fq.F(), fk.F(), fv.F(), null, false, out var stats, null);
                return new[] { output, stats };
            },
            RunDoubleOutputs = e =>
            {
                var output = e.FlashAttention(fq.D(), fk.D(), fv.D(), null, false, out var stats, null);
                return new[] { output, stats };
            }
        };

        // GroupedQueryAttention: Q [1,4,4,8], K/V [1,2,4,8], 2 queries per KV head.
        var gq = OpInput.Rand(2910, new[] { 1, 4, 4, 8 });
        var gk = OpInput.Rand(2911, new[] { 1, 2, 4, 8 });
        var gv = OpInput.Rand(2912, new[] { 1, 2, 4, 8 });
        yield return new OpCase("GroupedQueryAttention[q1,4,4,8;kv1,2,4,8]", "attention",
            e => e.GroupedQueryAttention(gq.F(), gk.F(), gv.F(), 2, null, false, out _),
            e => e.GroupedQueryAttention(gq.D(), gk.D(), gv.D(), 2, null, false, out _),
            ParityTol.Accum(1e-3), opMethod: "GroupedQueryAttention")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.Required,
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                var output = e.GroupedQueryAttention(gq.F(), gk.F(), gv.F(), 2, null, false, out var weights);
                return new[] { output, weights };
            },
            RunDoubleOutputs = e =>
            {
                var output = e.GroupedQueryAttention(gq.D(), gk.D(), gv.D(), 2, null, false, out var weights);
                return new[] { output, weights };
            }
        };

        // Rectangular CAUSAL GroupedQueryAttention — a KV-cache decode step: one query against a
        // 5-long cache. Every other GQA case here is square and non-causal, so the causal branch of
        // the grouped_query_attention kernels was unreachable from parity; a backend still masking on
        // the bare query index would attend to key 0 alone and diverge from the CPU engine. The CPU
        // side is pinned independently of any implementation by GqaRectangularCausalAlignmentTests,
        // so agreement here is not two implementations agreeing on the same mistake.
        var gqDecode = OpInput.Rand(2913, new[] { 1, 4, 1, 8 });
        var gkDecode = OpInput.Rand(2914, new[] { 1, 2, 5, 8 });
        var gvDecode = OpInput.Rand(2915, new[] { 1, 2, 5, 8 });
        yield return new OpCase("GroupedQueryAttention[q1,4,1,8;kv1,2,5,8;causal]", "attention",
            e => e.GroupedQueryAttention(gqDecode.F(), gkDecode.F(), gvDecode.F(), 2, null, true, out _),
            e => e.GroupedQueryAttention(gqDecode.D(), gkDecode.D(), gvDecode.D(), 2, null, true, out _),
            ParityTol.Accum(1e-3), opMethod: "GroupedQueryAttention")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.Required,
            TensorOutputContract = TensorOutputContract.HomogeneousMultiple,
            RunFloatOutputs = e =>
            {
                var output = e.GroupedQueryAttention(gqDecode.F(), gkDecode.F(), gvDecode.F(), 2, null, true, out var weights);
                return new[] { output, weights };
            },
            RunDoubleOutputs = e =>
            {
                var output = e.GroupedQueryAttention(gqDecode.D(), gkDecode.D(), gvDecode.D(), 2, null, true, out var weights);
                return new[] { output, weights };
            }
        };

        yield return new OpCase("ScaledDotProductAttentionGqa[q1,4,4,8;kv1,2,4,8;softcap1.5]", "attention",
            e => e.ScaledDotProductAttentionGqa(gq.F(), gk.F(), gv.F(), 0.35355339059, false, 1.5),
            e => e.ScaledDotProductAttentionGqa(gq.D(), gk.D(), gv.D(), 0.35355339059, false, 1.5),
            ParityTol.Accum(1e-3), opMethod: "ScaledDotProductAttentionGqa")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        // MultiHeadAttentionForward: input [B,S,dModel] = [2,4,8], projections [8,8], 2 heads.
        var mhaIn = OpInput.Rand(2920, new[] { 2, 4, 8 });
        var qw = OpInput.Rand(2921, new[] { 8, 8 });
        var kw = OpInput.Rand(2922, new[] { 8, 8 });
        var vw = OpInput.Rand(2923, new[] { 8, 8 });
        var ow = OpInput.Rand(2924, new[] { 8, 8 });
        yield return new OpCase("MultiHeadAttentionForward[2,4,8;h2]", "attention",
            e => e.MultiHeadAttentionForward(mhaIn.F(), qw.F(), kw.F(), vw.F(), ow.F(), 2, null),
            e => e.MultiHeadAttentionForward(mhaIn.D(), qw.D(), kw.D(), vw.D(), ow.D(), 2, null),
            ParityTol.Accum(1e-3), opMethod: "MultiHeadAttentionForward")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        bool[] mhaMaskData = Enumerable.Range(0, 2 * 2 * 4 * 4)
            .Select(index => index % 5 != 0)
            .ToArray();
        yield return new OpCase("MultiHeadAttentionForward[2,4,8;h2;mask]", "attention",
            e => e.MultiHeadAttentionForward(mhaIn.F(), qw.F(), kw.F(), vw.F(), ow.F(), 2,
                new Tensor<bool>((bool[])mhaMaskData.Clone(), new[] { 2, 2, 4, 4 })),
            e => e.MultiHeadAttentionForward(mhaIn.D(), qw.D(), kw.D(), vw.D(), ow.D(), 2,
                new Tensor<bool>((bool[])mhaMaskData.Clone(), new[] { 2, 2, 4, 4 })),
            ParityTol.Accum(1e-3), opMethod: "MultiHeadAttentionForward",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // FusedBatchNorm in eval mode (training=false) uses running stats -> deterministic identity-ish.
        var bnIn = OpInput.Rand(2930, new[] { 2, 4, 4, 4 });
        var gamma = OpInput.Rand(2931, new[] { 4 });
        var beta = OpInput.Rand(2932, new[] { 4 });
        var rMean = OpInput.Rand(2933, new[] { 4 });
        var rVar = OpInput.RandPositive(2934, new[] { 4 });
        yield return new OpCase("FusedBatchNorm[2,4,4,4;eval]", "norm",
            e => e.FusedBatchNorm(bnIn.F(), gamma.F(), beta.F(), rMean.F(), rVar.F(), 1e-5, 0.1, false, FusedActivationType.None, out _, out _),
            e => e.FusedBatchNorm(bnIn.D(), gamma.D(), beta.D(), rMean.D(), rVar.D(), 1e-5, 0.1, false, FusedActivationType.None, out _, out _),
            ParityTol.Accum(1e-3), opMethod: "FusedBatchNorm");
    }

    // 1D/transpose conv backward kernels, interpolate, dropout(eval).
    public static IEnumerable<OpCase> SortConvInterp()
    {
        // Conv1D backward kernel: input [1,2,8], kernel [3,2,3] -> out [1,3,6].
        var go1d = OpInput.Rand(2810, new[] { 1, 3, 6 });
        var in1d = OpInput.Rand(2811, new[] { 1, 2, 8 });
        yield return new OpCase("Conv1DBackwardKernel[go1,3,6;in1,2,8]", "conv",
            e => e.Conv1DBackwardKernel(go1d.F(), in1d.F(), new[] { 3, 2, 3 }, 1, 0, 1),
            e => e.Conv1DBackwardKernel(go1d.D(), in1d.D(), new[] { 3, 2, 3 }, 1, 0, 1),
            ParityTol.Accum(1e-3), opMethod: "Conv1DBackwardKernel", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Depthwise conv1d backward kernel: input [1,4,8], kernelShape [4,1,3] -> out [1,4,6].
        var dwGo1 = OpInput.Rand(2820, new[] { 1, 4, 6 });
        var dwIn1 = OpInput.Rand(2821, new[] { 1, 4, 8 });
        yield return new OpCase("DepthwiseConv1DBackwardKernel[go1,4,6;in1,4,8]", "conv",
            e => e.DepthwiseConv1DBackwardKernel(dwGo1.F(), dwIn1.F(), new[] { 4, 1, 3 }, 1, 0),
            e => e.DepthwiseConv1DBackwardKernel(dwGo1.D(), dwIn1.D(), new[] { 4, 1, 3 }, 1, 0),
            ParityTol.Accum(1e-3), opMethod: "DepthwiseConv1DBackwardKernel", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // ConvTranspose2D backward kernel: convT input [1,2,4,4] kernel [2,3,2,2] stride2 -> [1,3,8,8].
        var ct2Go = OpInput.Rand(2830, new[] { 1, 3, 8, 8 });
        var ct2In = OpInput.Rand(2831, new[] { 1, 2, 4, 4 });
        yield return new OpCase("ConvTranspose2DBackwardKernel[go1,3,8,8;in1,2,4,4]", "conv",
            e => e.ConvTranspose2DBackwardKernel(ct2Go.F(), ct2In.F(), new[] { 2, 3, 2, 2 }, new[] { 2, 2 }, new[] { 0, 0 }),
            e => e.ConvTranspose2DBackwardKernel(ct2Go.D(), ct2In.D(), new[] { 2, 3, 2, 2 }, new[] { 2, 2 }, new[] { 0, 0 }),
            ParityTol.Accum(1e-3), opMethod: "ConvTranspose2DBackwardKernel", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Interpolate [1,2,4,4] -> [8,8] bilinear.
        var interpIn = OpInput.Rand(2840, new[] { 1, 2, 4, 4 });
        yield return new OpCase("Interpolate[1,2,4,4->8,8;bilinear]", "resize",
            e => e.Interpolate(interpIn.F(), new[] { 8, 8 }, InterpolateMode.Bilinear, false),
            e => e.Interpolate(interpIn.D(), new[] { 8, 8 }, InterpolateMode.Bilinear, false),
            ParityTol.Accum(1e-3), opMethod: "Interpolate");
        yield return new OpCase("InterpolateByScale[1,2,4,4;x2;nearest]", "resize",
            e => e.InterpolateByScale(interpIn.F(), new double[] { 2, 2 }, InterpolateMode.Nearest, false),
            e => e.InterpolateByScale(interpIn.D(), new double[] { 2, 2 }, InterpolateMode.Nearest, false),
            ParityTol.Exact, opMethod: "InterpolateByScale");

        // Dropout in eval mode (training=false) is a deterministic identity.
        var dropIn = OpInput.Rand(2850, new[] { 4, 6 });
        yield return new OpCase("Dropout[4,6;eval]", "regularize",
            e => e.Dropout(dropIn.F(), 0.5, false, out _),
            e => e.Dropout(dropIn.D(), 0.5, false, out _),
            ParityTol.Exact, opMethod: "Dropout");
    }

    // 3D conv backward kernels/inputs, ConvTranspose3D, depthwise-conv backward, box-IoU + convert.
    public static IEnumerable<OpCase> Conv3DBoxIou()
    {
        // Conv3D shapes: input [1,2,4,4,4], kernel [3,2,2,2,2] -> output [1,3,3,3,3].
        var go3d = OpInput.Rand(2700, new[] { 1, 3, 3, 3, 3 });
        var in3d = OpInput.Rand(2701, new[] { 1, 2, 4, 4, 4 });
        var k3d = OpInput.Rand(2702, new[] { 3, 2, 2, 2, 2 });
        yield return new OpCase("Conv3DBackwardKernel[go1,3,3,3,3;in1,2,4,4,4]", "conv",
            e => e.Conv3DBackwardKernel(go3d.F(), in3d.F(), new[] { 3, 2, 2, 2, 2 }, new[] { 1, 1, 1 }, new[] { 0, 0, 0 }, new[] { 1, 1, 1 }),
            e => e.Conv3DBackwardKernel(go3d.D(), in3d.D(), new[] { 3, 2, 2, 2, 2 }, new[] { 1, 1, 1 }, new[] { 0, 0, 0 }, new[] { 1, 1, 1 }),
            ParityTol.Accum(1e-3), opMethod: "Conv3DBackwardKernel", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("Conv3DBackwardInput[go1,3,3,3,3;k3,2,2,2,2]", "conv",
            e => e.Conv3DBackwardInput(go3d.F(), k3d.F(), new[] { 1, 2, 4, 4, 4 }, new[] { 1, 1, 1 }, new[] { 0, 0, 0 }, new[] { 1, 1, 1 }),
            e => e.Conv3DBackwardInput(go3d.D(), k3d.D(), new[] { 1, 2, 4, 4, 4 }, new[] { 1, 1, 1 }, new[] { 0, 0, 0 }, new[] { 1, 1, 1 }),
            ParityTol.Accum(1e-3), opMethod: "Conv3DBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // ConvTranspose3D: input [1,2,2,2,2], kernel [2,3,2,2,2] (inC,outC,kD,kH,kW), stride 2.
        var ctIn = OpInput.Rand(2710, new[] { 1, 2, 2, 2, 2 });
        var ctK = OpInput.Rand(2711, new[] { 2, 3, 2, 2, 2 });
        yield return new OpCase("ConvTranspose3D[1,2,2,2,2;k2,3,2,2,2]", "conv",
            e => e.ConvTranspose3D(ctIn.F(), ctK.F(), new[] { 2, 2, 2 }, new[] { 0, 0, 0 }, new[] { 0, 0, 0 }),
            e => e.ConvTranspose3D(ctIn.D(), ctK.D(), new[] { 2, 2, 2 }, new[] { 0, 0, 0 }, new[] { 0, 0, 0 }),
            ParityTol.Accum(1e-3), opMethod: "ConvTranspose3D");

        // Depthwise conv2d backward kernel: gradOutput/input [1,4,8,8], kernelShape [4,1,3,3].
        var dwGo = OpInput.Rand(2720, new[] { 1, 4, 6, 6 });
        var dwIn = OpInput.Rand(2721, new[] { 1, 4, 8, 8 });
        yield return new OpCase("DepthwiseConv2DBackwardKernel[go1,4,6,6;in1,4,8,8]", "conv",
            e => e.DepthwiseConv2DBackwardKernel(dwGo.F(), dwIn.F(), new[] { 4, 1, 3, 3 }, new[] { 1, 1 }, new[] { 0, 0 }),
            e => e.DepthwiseConv2DBackwardKernel(dwGo.D(), dwIn.D(), new[] { 4, 1, 3, 3 }, new[] { 1, 1 }, new[] { 0, 0 }),
            ParityTol.Accum(1e-3), opMethod: "DepthwiseConv2DBackwardKernel", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Box-IoU variants: boxesA [3,4], boxesB [2,4] in XYXY.
        var ba = OpInput.From(new double[] { 0, 0, 2, 2, 1, 1, 3, 4, 0, 1, 4, 3 }, new[] { 3, 4 });
        var bb = OpInput.From(new double[] { 0, 0, 2, 3, 1, 0, 3, 3 }, new[] { 2, 4 });
        yield return new OpCase("CompleteBoxIou[3,4;2,4]", "box",
            e => e.CompleteBoxIou(ba.F(), bb.F()), e => e.CompleteBoxIou(ba.D(), bb.D()),
            ParityTol.Accum(1e-3), opMethod: "CompleteBoxIou");
        yield return new OpCase("DistanceBoxIou[3,4;2,4]", "box",
            e => e.DistanceBoxIou(ba.F(), bb.F()), e => e.DistanceBoxIou(ba.D(), bb.D()),
            ParityTol.Accum(1e-3), opMethod: "DistanceBoxIou");
        yield return new OpCase("BoxConvert[3,4;XYXY->XYWH]", "box",
            e => e.BoxConvert(ba.F(), BoxFormat.XYXY, BoxFormat.XYWH),
            e => e.BoxConvert(ba.D(), BoxFormat.XYXY, BoxFormat.XYWH),
            ParityTol.Accum(1e-4), opMethod: "BoxConvert");
    }

    // Fused-linear (activation enum), RoI align/pool, NLL/KL losses.
    public static IEnumerable<OpCase> FusedRoiLoss()
    {
        var lin = OpInput.Rand(2600, new[] { 4, 8 });
        var w = OpInput.Rand(2601, new[] { 8, 6 });
        var bias = OpInput.Rand(2602, new[] { 6 });
        yield return new OpCase("FusedLinear[4,8;w8,6;None]", "matmul",
            e => e.FusedLinear(lin.F(), w.F(), bias.F(), FusedActivationType.None, null),
            e => e.FusedLinear(lin.D(), w.D(), bias.D(), FusedActivationType.None, null), ParityTol.Accum(1e-3), opMethod: "FusedLinear");

        var img = OpInput.Rand(2610, new[] { 1, 2, 8, 8 });
        var boxes = OpInput.From(new double[] { 0, 0, 0, 4, 4, 0, 1, 1, 6, 6, 0, 2, 0, 8, 5 }, new[] { 3, 5 });
        yield return new OpCase("RoIAlign[1,2,8,8;b3;o2x2]", "pool",
            e => e.RoIAlign(img.F(), boxes.F(), 2, 2, 1f, 2, false), e => e.RoIAlign(img.D(), boxes.D(), 2, 2, 1f, 2, false), ParityTol.Accum(1e-3), opMethod: "RoIAlign");
        yield return new OpCase("RoIPool[1,2,8,8;b3;o2x2]", "pool",
            e => e.RoIPool(img.F(), boxes.F(), 2, 2, 1f), e => e.RoIPool(img.D(), boxes.D(), 2, 2, 1f), ParityTol.Exact, opMethod: "RoIPool");

        var lp = OpInput.Rand(2620, new[] { 4, 8 }, -3.0, 3.0);
        var tg = OpInput.Rand(2621, new[] { 4, 8 }, 0.0, 1.0);
        // FIXED (#775): GPU nll_loss kernel read the float targets buffer as int* (bit-pattern
        // reinterpret -> always out of range -> loss 0). Kernel now takes float* and truncates the
        // value (int)targets[b], matching CpuEngine.TensorNLLLoss.
        yield return new OpCase("TensorNLLLoss[4,8]", "loss", e => e.TensorNLLLoss(e.TensorLogSoftmax(lp.F(), -1), tg.F()), e => e.TensorNLLLoss(e.TensorLogSoftmax(lp.D(), -1), tg.D()), ParityTol.Accum(1e-3), opMethod: "TensorNLLLoss");
        yield return new OpCase("TensorKLDivLoss[4,8]", "loss", e => e.TensorKLDivLoss(e.TensorLogSoftmax(lp.F(), -1), e.TensorSoftmax(tg.F(), -1)), e => e.TensorKLDivLoss(e.TensorLogSoftmax(lp.D(), -1), e.TensorSoftmax(tg.D(), -1)), ParityTol.Accum(1e-3), opMethod: "TensorKLDivLoss");
    }

    // Geometry / NeRF: affine-grid, volume-render, spherical harmonics, upsample backward.
    public static IEnumerable<OpCase> GeometryNerf()
    {
        yield return new OpCase("AffineGrid[2,2,3->4,4]", "geometry",
            e => e.AffineGrid(OpInput.Rand(2500, new[] { 2, 2, 3 }, -1.0, 1.0).F(), 4, 4),
            e => e.AffineGrid(OpInput.Rand(2500, new[] { 2, 2, 3 }, -1.0, 1.0).D(), 4, 4), ParityTol.Accum(1e-3), opMethod: "AffineGrid");
        yield return new OpCase("AffineGrid3D[2,3,4->2,2,2]", "geometry",
            e => e.AffineGrid3D(OpInput.Rand(2501, new[] { 2, 3, 4 }, -1.0, 1.0).F(), 2, 2, 2, false),
            e => e.AffineGrid3D(OpInput.Rand(2501, new[] { 2, 3, 4 }, -1.0, 1.0).D(), 2, 2, 2, false), ParityTol.Accum(1e-3), opMethod: "AffineGrid3D");
        yield return new OpCase("VolumeRendering[2,4,3]", "geometry",
            e => e.VolumeRendering(OpInput.Rand(2502, new[] { 2, 4, 3 }, 0.0, 1.0).F(), OpInput.RandPositive(2503, new[] { 2, 4 }, 0.1, 2.0).F(), OpInput.RandPositive(2504, new[] { 2, 4 }, 0.1, 1.0).F()),
            e => e.VolumeRendering(OpInput.Rand(2502, new[] { 2, 4, 3 }, 0.0, 1.0).D(), OpInput.RandPositive(2503, new[] { 2, 4 }, 0.1, 2.0).D(), OpInput.RandPositive(2504, new[] { 2, 4 }, 0.1, 1.0).D()), ParityTol.Accum(1e-3), opMethod: "VolumeRendering");
        // EvaluateSphericalHarmonics left pending: its SH-coefficient tensor layout for a given degree
        // needs the exact convention (a naive [N,(deg+1)^2*3] shape indexed out of bounds).

        yield return new OpCase("PixelShuffleBackward[1,1,8,8->1,4,4,4]", "shape",
            e => e.PixelShuffleBackward(OpInput.Rand(2510, new[] { 1, 1, 8, 8 }).F(), new[] { 1, 4, 4, 4 }, 2),
            e => e.PixelShuffleBackward(OpInput.Rand(2510, new[] { 1, 1, 8, 8 }).D(), new[] { 1, 4, 4, 4 }, 2), ParityTol.Exact, opMethod: "PixelShuffleBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("UpsampleBackward[1,2,8,8->1,2,4,4]", "shape",
            e => e.UpsampleBackward(OpInput.Rand(2511, new[] { 1, 2, 8, 8 }).F(), new[] { 1, 2, 4, 4 }, 2, 2),
            e => e.UpsampleBackward(OpInput.Rand(2511, new[] { 1, 2, 8, 8 }).D(), new[] { 1, 2, 4, 4 }, 2, 2), ParityTol.Accum(1e-3), opMethod: "UpsampleBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("Upsample3DBackward[1,2,4,4,4->1,2,2,2,2]", "shape",
            e => e.Upsample3DBackward(OpInput.Rand(2512, new[] { 1, 2, 4, 4, 4 }).F(), new[] { 1, 2, 2, 2, 2 }, 2, 2, 2),
            e => e.Upsample3DBackward(OpInput.Rand(2512, new[] { 1, 2, 4, 4, 4 }).D(), new[] { 1, 2, 2, 2, 2 }, 2, 2, 2), ParityTol.Accum(1e-3), opMethod: "Upsample3DBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        // Unequal scales per axis, so a wrong axis in the gradient-to-input index map cannot cancel out.
        yield return new OpCase("Upsample3DBackward[2,3,4,3,6->2,3,2,3,2;2x1x3]", "shape",
            e => e.Upsample3DBackward(OpInput.Rand(2513, new[] { 2, 3, 4, 3, 6 }).F(), new[] { 2, 3, 2, 3, 2 }, 2, 1, 3),
            e => e.Upsample3DBackward(OpInput.Rand(2513, new[] { 2, 3, 4, 3, 6 }).D(), new[] { 2, 3, 2, 3, 2 }, 2, 1, 3), ParityTol.Accum(1e-3), opMethod: "Upsample3DBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    // Audio (mu-law), FFT, gaussian-splat covariance, gumbel-softmax backward.
    public static IEnumerable<OpCase> AudioFftSplat()
    {
        var q = new int[8]; for (int i = 0; i < 8; i++) q[i] = i * 30 + 5;
        yield return new OpCase("MuLawDecoding[idx8;q256]", "audio",
            e => e.MuLawDecoding<float>(new Tensor<int>((int[])q.Clone(), new[] { 8 }), 256),
            e => e.MuLawDecoding<double>(new Tensor<int>((int[])q.Clone(), new[] { 8 }), 256), ParityTol.Ulp(16, 1e-6), opMethod: "MuLawDecoding",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);
        yield return new OpCase("RFFT[16]", "fft", e => e.RFFT(OpInput.Rand(2400, new[] { 16 }).F()), e => e.RFFT(OpInput.Rand(2400, new[] { 16 }).D()), ParityTol.Accum(1e-3), opMethod: "RFFT")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("Spectrogram[1,64;n16h8w16]", "audio", e => e.Spectrogram(OpInput.Rand(2401, new[] { 1, 64 }).F(), 16, 8, 16, null), e => e.Spectrogram(OpInput.Rand(2401, new[] { 1, 64 }).D(), 16, 8, 16, null), ParityTol.Accum(1e-3), opMethod: "Spectrogram");
        // StftPhase runs the same StftMagPhase kernel as Spectrogram and keeps the other output, so
        // without a case of its own the GPU override would be entirely unexercised - it is
        // float-only and needs a backend, which the double-precision gradient tests never provide.
        //
        // Compared through cos and sin rather than directly. The output is WRAPPED phase, so two
        // correct implementations may report +pi and -pi for the same angle and differ by exactly
        // 2*pi: comparing raw values, CPU gave 3.1415927 and GPU -3.1415923 at bin 72, a 2157060020
        // ULP "disagreement" that is really no disagreement at all. cos and sin are continuous
        // across the cut, and the pair pins the angle uniquely mod 2*pi where either alone would
        // leave a reflection unconstrained.
        //
        // Seed 7 rather than the 2401 used elsewhere in this file. Under 2401 one bin landed with
        // its phase on the cut, where CPU and GPU drifted 6e-6 radians apart - invisible in cos,
        // which is at a turning point near +/-pi, but passed through one for one by sin, which is
        // at maximum slope there. Choosing an input that keeps the bins off the cut is a fixture
        // fix; widening the tolerance to accommodate it would not have been.
        yield return new OpCase("StftPhaseCos[1,64;n16h8w16]", "audio", e => e.TensorCos(e.StftPhase(OpInput.Rand(7, new[] { 1, 64 }).F(), 16, 8, 16, null)), e => e.TensorCos(e.StftPhase(OpInput.Rand(7, new[] { 1, 64 }).D(), 16, 8, 16, null)), ParityTol.Accum(1e-3), opMethod: "StftPhase");
        yield return new OpCase("StftPhaseSin[1,64;n16h8w16]", "audio", e => e.TensorSin(e.StftPhase(OpInput.Rand(7, new[] { 1, 64 }).F(), 16, 8, 16, null)), e => e.TensorSin(e.StftPhase(OpInput.Rand(7, new[] { 1, 64 }).D(), 16, 8, 16, null)), ParityTol.Accum(1e-3), opMethod: "StftPhase");

        var lg = OpInput.Rand(2410, new[] { 4, 8 }, -3.0, 3.0);
        var gg = OpInput.Rand(2411, new[] { 4, 8 });
        yield return new OpCase("GumbelSoftmaxBackward[4,8]", "activation-bwd", e => e.GumbelSoftmaxBackward(gg.F(), e.TensorSoftmax(lg.F(), -1), 1.0, -1), e => e.GumbelSoftmaxBackward(gg.D(), e.TensorSoftmax(lg.D(), -1), 1.0, -1), ParityTol.Accum(1e-3), opMethod: "GumbelSoftmaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        yield return new OpCase("ComputeGaussianCovariance[3,4;3,3]", "geometry",
            e => e.ComputeGaussianCovariance(OpInput.Rand(2420, new[] { 3, 4 }, -1.0, 1.0).F(), OpInput.RandPositive(2421, new[] { 3, 3 }, 0.2, 1.5).F()),
            e => e.ComputeGaussianCovariance(OpInput.Rand(2420, new[] { 3, 4 }, -1.0, 1.0).D(), OpInput.RandPositive(2421, new[] { 3, 3 }, 0.2, 1.5).D()), ParityTol.Accum(1e-3), opMethod: "ComputeGaussianCovariance");
    }

    // More activation/conv/embedding backward ops.
    public static IEnumerable<OpCase> MoreBackward()
    {
        var s = new[] { 4, 8 };
        var go = OpInput.Rand(2300, s);
        var inp = OpInput.Rand(2301, s, -3.0, 3.0);
        yield return new OpCase("ThresholdBackward[4,8]", "activation-bwd", e => e.ThresholdBackward(go.F(), inp.F(), 0.0), e => e.ThresholdBackward(go.D(), inp.D(), 0.0), ParityTol.Exact, opMethod: "ThresholdBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("ReciprocalBackward[4,8]", "activation-bwd", e => e.ReciprocalBackward(go.F(), OpInput.Rand(2302, s, 0.5, 3.0).F()), e => e.ReciprocalBackward(go.D(), OpInput.Rand(2302, s, 0.5, 3.0).D()), ParityTol.Ulp(8, 1e-6), opMethod: "ReciprocalBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        {
            var maskD = new double[32]; var rng = new Random(2303); for (int i = 0; i < 32; i++) maskD[i] = rng.NextDouble() < 0.5 ? 0.0 : 2.0;
            var mask = OpInput.FixedFrom(maskD, s);
            yield return new OpCase("DropoutBackward[4,8]", "activation-bwd", e => e.DropoutBackward(go.F(), mask.F(), 0.5), e => e.DropoutBackward(go.D(), mask.D(), 0.5), ParityTol.Ulp(4, 1e-6), opMethod: "DropoutBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        }
        // FIXED (#775): GPU CrossEntropyBackward set all kernel args but never dispatched the kernel
        // (missing Execute1D), so gradInput was never written and the GPU returned all-zero gradients.
        {
            var cep = OpInput.Rand(2304, s, -3.0, 3.0); var cet = OpInput.Rand(2305, s, 0.0, 1.0);
            yield return new OpCase("CrossEntropyBackward[4,8]", "loss-bwd",
                e => e.CrossEntropyBackward(e.TensorSoftmax(cep.F(), -1), cet.F()), e => e.CrossEntropyBackward(e.TensorSoftmax(cep.D(), -1), cet.D()), ParityTol.Accum(1e-3), opMethod: "CrossEntropyBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        }

        yield return new OpCase("Conv1DBackwardInput[1,8,14->1,3,16]", "conv",
            e => e.Conv1DBackwardInput(OpInput.Rand(2310, new[] { 1, 8, 14 }).F(), OpInput.Rand(2311, new[] { 8, 3, 3 }).F(), new[] { 1, 3, 16 }, 1, 0, 1),
            e => e.Conv1DBackwardInput(OpInput.Rand(2310, new[] { 1, 8, 14 }).D(), OpInput.Rand(2311, new[] { 8, 3, 3 }).D(), new[] { 1, 3, 16 }, 1, 0, 1), ParityTol.Accum(1e-3), opMethod: "Conv1DBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("ConvTranspose2DBackwardInput[1,8,8,8->1,4,4,4]", "conv",
            e => e.ConvTranspose2DBackwardInput(OpInput.Rand(2312, new[] { 1, 8, 8, 8 }).F(), OpInput.Rand(2313, new[] { 4, 8, 2, 2 }).F(), new[] { 1, 4, 4, 4 }, new[] { 2, 2 }, new[] { 0, 0 }),
            e => e.ConvTranspose2DBackwardInput(OpInput.Rand(2312, new[] { 1, 8, 8, 8 }).D(), OpInput.Rand(2313, new[] { 4, 8, 2, 2 }).D(), new[] { 1, 4, 4, 4 }, new[] { 2, 2 }, new[] { 0, 0 }), ParityTol.Accum(1e-3), opMethod: "ConvTranspose2DBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("DepthwiseConv1DBackwardInput[1,4,14->1,4,16]", "conv",
            e => e.DepthwiseConv1DBackwardInput(OpInput.Rand(2314, new[] { 1, 4, 14 }).F(), OpInput.Rand(2315, new[] { 4, 1, 3 }).F(), new[] { 1, 4, 16 }, 1, 0),
            e => e.DepthwiseConv1DBackwardInput(OpInput.Rand(2314, new[] { 1, 4, 14 }).D(), OpInput.Rand(2315, new[] { 4, 1, 3 }).D(), new[] { 1, 4, 16 }, 1, 0), ParityTol.Accum(1e-3), opMethod: "DepthwiseConv1DBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        yield return new OpCase("EmbeddingBackward[go4,8;v10]", "index",
            e => e.EmbeddingBackward(OpInput.Rand(2320, new[] { 4, 8 }).F(), new Tensor<int>(new[] { 1, 3, 0, 5 }, new[] { 4 }), 10, 8),
            e => e.EmbeddingBackward(OpInput.Rand(2320, new[] { 4, 8 }).D(), new Tensor<int>(new[] { 1, 3, 0, 5 }, new[] { 4 }), 10, 8), ParityTol.Ulp(8, 1e-6), opMethod: "EmbeddingBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
    }

    // GLU-variant backward (validates the gating-half fix), crop/pad backward, softmax-variant backward.
    public static IEnumerable<OpCase> GluCropSoftmaxBwd()
    {
        var inp = OpInput.Rand(2200, new[] { 4, 16 }, -3.0, 3.0);
        var go = OpInput.Rand(2201, new[] { 4, 8 });
        yield return new OpCase("GLUBackward[4,16]", "activation-bwd", e => e.GLUBackward(go.F(), inp.F(), -1), e => e.GLUBackward(go.D(), inp.D(), -1), ParityTol.Accum(1e-3), opMethod: "GLUBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("GeGLUBackward[4,16]", "activation-bwd", e => e.GeGLUBackward(go.F(), inp.F(), -1), e => e.GeGLUBackward(go.D(), inp.D(), -1), ParityTol.Accum(2e-3), opMethod: "GeGLUBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("SwiGLUBackward[4,16]", "activation-bwd", e => e.SwiGLUBackward(go.F(), inp.F(), -1), e => e.SwiGLUBackward(go.D(), inp.D(), -1), ParityTol.Accum(1e-3), opMethod: "SwiGLUBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("ReGLUBackward[4,16]", "activation-bwd", e => e.ReGLUBackward(go.F(), inp.F(), -1), e => e.ReGLUBackward(go.D(), inp.D(), -1), ParityTol.Ulp(4, 1e-6), opMethod: "ReGLUBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        yield return new OpCase("CropBackward[1,2,4,4->1,2,8,8]", "shape",
            e => e.CropBackward(OpInput.Rand(2210, new[] { 1, 2, 4, 4 }).F(), new[] { 1, 2, 8, 8 }, 1, 1),
            e => e.CropBackward(OpInput.Rand(2210, new[] { 1, 2, 4, 4 }).D(), new[] { 1, 2, 8, 8 }, 1, 1), ParityTol.Exact, opMethod: "CropBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("PadBackward[1,2,10,10->1,2,8,8]", "shape",
            e => e.PadBackward(OpInput.Rand(2211, new[] { 1, 2, 10, 10 }).F(), 1, 1, new[] { 1, 2, 8, 8 }),
            e => e.PadBackward(OpInput.Rand(2211, new[] { 1, 2, 10, 10 }).D(), 1, 1, new[] { 1, 2, 8, 8 }), ParityTol.Exact, opMethod: "PadBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        var lg = OpInput.Rand(2220, new[] { 4, 8 }, -3.0, 3.0);
        var sgo = OpInput.Rand(2221, new[] { 4, 8 });
        yield return new OpCase("SparsemaxBackward[4,8]", "activation-bwd", e => e.SparsemaxBackward(sgo.F(), e.Sparsemax(lg.F(), -1), -1), e => e.SparsemaxBackward(sgo.D(), e.Sparsemax(lg.D(), -1), -1), ParityTol.Accum(1e-3), opMethod: "SparsemaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    // Fused-linear activation variants + affine batchnorm.
    public static IEnumerable<OpCase> FusedLinAffine()
    {
        var lin = OpInput.Rand(2100, new[] { 4, 8 });
        var w = OpInput.Rand(2101, new[] { 8, 6 });
        var bias = OpInput.Rand(2102, new[] { 6 });
        yield return new OpCase("FusedLinearSigmoid[4,8;w8,6]", "matmul", e => e.FusedLinearSigmoid(lin.F(), w.F(), bias.F()), e => e.FusedLinearSigmoid(lin.D(), w.D(), bias.D()), ParityTol.Accum(1e-3), opMethod: "FusedLinearSigmoid")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("FusedLinearTanh[4,8;w8,6]", "matmul", e => e.FusedLinearTanh(lin.F(), w.F(), bias.F()), e => e.FusedLinearTanh(lin.D(), w.D(), bias.D()), ParityTol.Accum(1e-3), opMethod: "FusedLinearTanh")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("FusedLinearSwish[4,8;w8,6]", "matmul", e => e.FusedLinearSwish(lin.F(), w.F(), bias.F()), e => e.FusedLinearSwish(lin.D(), w.D(), bias.D()), ParityTol.Accum(1e-3), opMethod: "FusedLinearSwish")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        var bx = OpInput.Rand(2110, new[] { 2, 4, 4, 4 });
        var bg = OpInput.Rand(2111, new[] { 4 }, 0.5, 1.5);
        var bb = OpInput.Rand(2112, new[] { 4 }, -0.2, 0.2);
        var bm = OpInput.Rand(2113, new[] { 4 }, -0.5, 0.5);
        var bv = OpInput.Rand(2114, new[] { 4 }, 0.5, 1.5);
        yield return new OpCase("BatchNormAffine[2,4,4,4]", "norm", e => e.BatchNormAffine(bx.F(), bg.F(), bb.F(), bm.F(), bv.F(), 1e-5), e => e.BatchNormAffine(bx.D(), bg.D(), bb.D(), bm.D(), bv.D(), 1e-5), ParityTol.Accum(1e-3), opMethod: "BatchNormAffine");
    }

    // Stack variants, index-copy/fill/put, embedding-from-float, cartesian-prod, softmax-backward.
    public static IEnumerable<OpCase> StackIndexEmbed()
    {
        var c1 = OpInput.Rand(2000, new[] { 4, 8 });
        var c2 = OpInput.Rand(2001, new[] { 4, 8 });
        Tensor<float>[] Fs() => new[] { c1.F(), c2.F() };
        Tensor<double>[] Ds() => new[] { c1.D(), c2.D() };
        yield return new OpCase("TensorVStack[2x4,8]", "shape", e => e.TensorVStack(Fs()), e => e.TensorVStack(Ds()), ParityTol.Exact, opMethod: "TensorVStack");
        yield return new OpCase("TensorHStack[2x4,8]", "shape", e => e.TensorHStack(Fs()), e => e.TensorHStack(Ds()), ParityTol.Exact, opMethod: "TensorHStack");
        yield return new OpCase("TensorColumnStack[2x4,8]", "shape", e => e.TensorColumnStack(Fs()), e => e.TensorColumnStack(Ds()), ParityTol.Exact, opMethod: "TensorColumnStack");
        yield return new OpCase("TensorRowStack[2x4,8]", "shape", e => e.TensorRowStack(Fs()), e => e.TensorRowStack(Ds()), ParityTol.Exact, opMethod: "TensorRowStack");
        yield return new OpCase("TensorDStack[2x4,8]", "shape", e => e.TensorDStack(Fs()), e => e.TensorDStack(Ds()), ParityTol.Exact, opMethod: "TensorDStack");

        var m = OpInput.Rand(2010, new[] { 4, 8 });
        yield return new OpCase("TensorPut[4,8;idx3]", "index",
            e => e.TensorPut(m.F(), new Tensor<int>(new[] { 0, 10, 25 }, new[] { 3 }), OpInput.Rand(2011, new[] { 3 }).F()),
            e => e.TensorPut(m.D(), new Tensor<int>(new[] { 0, 10, 25 }, new[] { 3 }), OpInput.Rand(2011, new[] { 3 }).D()), ParityTol.Exact, opMethod: "TensorPut",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);
        yield return new OpCase("TensorIndexCopy[4,8;ax0]", "index",
            e => e.TensorIndexCopy(m.F(), 0, new Tensor<int>(new[] { 0, 2 }, new[] { 2 }), OpInput.Rand(2012, new[] { 2, 8 }).F()),
            e => e.TensorIndexCopy(m.D(), 0, new Tensor<int>(new[] { 0, 2 }, new[] { 2 }), OpInput.Rand(2012, new[] { 2, 8 }).D()), ParityTol.Exact, opMethod: "TensorIndexCopy",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("TensorIndexFill[4,8;ax0]", "index",
            e => e.TensorIndexFill(m.F(), 0, new Tensor<int>(new[] { 1, 3 }, new[] { 2 }), 0.5f),
            e => e.TensorIndexFill(m.D(), 0, new Tensor<int>(new[] { 1, 3 }, new[] { 2 }), 0.5), ParityTol.Exact, opMethod: "TensorIndexFill",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);

        yield return new OpCase("TensorGatherClassValues[2,3,4;cls6]", "index",
            e => e.TensorGatherClassValues(OpInput.Rand(2021, new[] { 2, 3, 4 }).F(), OpInput.FixedFrom(new double[] { 0, 3, -1, 4, 1, 2 }, new[] { 2, 3 }).F()),
            e => e.TensorGatherClassValues(OpInput.Rand(2021, new[] { 2, 3, 4 }).D(), OpInput.FixedFrom(new double[] { 0, 3, -1, 4, 1, 2 }, new[] { 2, 3 }).D()), ParityTol.Exact, opMethod: "TensorGatherClassValues");
        yield return new OpCase("TensorEmbeddingLookupFromFloatIndices[10,8;idx4]", "index",
            e => e.TensorEmbeddingLookupFromFloatIndices(OpInput.Rand(2020, new[] { 10, 8 }).F(), OpInput.FixedFrom(new double[] { 1, 3, 0, 5 }, new[] { 4 }).F()),
            e => e.TensorEmbeddingLookupFromFloatIndices(OpInput.Rand(2020, new[] { 10, 8 }).D(), OpInput.FixedFrom(new double[] { 1, 3, 0, 5 }, new[] { 4 }).D()), ParityTol.Exact, opMethod: "TensorEmbeddingLookupFromFloatIndices");
        yield return new OpCase("TensorCartesianProd[2.3]", "shape",
            e => e.TensorCartesianProd(new[] { OpInput.Rand(2021, new[] { 2 }).F(), OpInput.Rand(2022, new[] { 3 }).F() }),
            e => e.TensorCartesianProd(new[] { OpInput.Rand(2021, new[] { 2 }).D(), OpInput.Rand(2022, new[] { 3 }).D() }), ParityTol.Exact, opMethod: "TensorCartesianProd");

        var logits = OpInput.Rand(2030, new[] { 4, 8 }, -4.0, 4.0);
        var sgo = OpInput.Rand(2031, new[] { 4, 8 });
        // FIXED (#775): the GPU TensorSoftmaxBackward override called the backend as
        // SoftmaxBackward(softmaxOutput, gradOutput, ...) but the kernel signature is
        // SoftmaxBackward(gradOutput, output, ...) — the two inputs were swapped, so it computed
        // g*(s - dot(g,s)) instead of s*(g - dot(g,s)). Args corrected.
        yield return new OpCase("TensorSoftmaxBackward[4,8]", "activation-bwd",
            e => e.TensorSoftmaxBackward(e.TensorSoftmax(logits.F(), -1), sgo.F(), -1),
            e => e.TensorSoftmaxBackward(e.TensorSoftmax(logits.D(), -1), sgo.D(), -1), ParityTol.Accum(1e-3), opMethod: "TensorSoftmaxBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    // Norm-family backward (forward run inline for saved stats), conv/pool backward, global-max, mse/ce bwd.
    public static IEnumerable<OpCase> NormConvBackward()
    {
        var x = OpInput.Rand(1900, new[] { 4, 64 });
        var g = OpInput.Rand(1901, new[] { 64 }, 0.5, 1.5);
        var beta = OpInput.Rand(1902, new[] { 64 }, -0.2, 0.2);
        var go = OpInput.Rand(1903, new[] { 4, 64 });
        yield return new OpCase("LayerNormBackward[4,64]", "norm-bwd",
            e => { e.LayerNorm(x.F(), g.F(), beta.F(), 1e-5, out var mn, out var vr); return e.LayerNormBackward(go.F(), x.F(), g.F(), mn, vr, 1e-5, out _, out _); },
            e => { e.LayerNorm(x.D(), g.D(), beta.D(), 1e-5, out var mn, out var vr); return e.LayerNormBackward(go.D(), x.D(), g.D(), mn, vr, 1e-5, out _, out _); }, ParityTol.Accum(2e-3), opMethod: "LayerNormBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("LayerNormBackwardGradGamma[4,64]", "norm-bwd",
            e => { e.LayerNorm(x.F(), g.F(), beta.F(), 1e-5, out var mn, out var vr); e.LayerNormBackward(go.F(), x.F(), g.F(), mn, vr, 1e-5, out var gg, out _); return gg; },
            e => { e.LayerNorm(x.D(), g.D(), beta.D(), 1e-5, out var mn, out var vr); e.LayerNormBackward(go.D(), x.D(), g.D(), mn, vr, 1e-5, out var gg, out _); return gg; }, ParityTol.Accum(2e-3), opMethod: "LayerNormBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("LayerNormBackwardGradBeta[4,64]", "norm-bwd",
            e => { e.LayerNorm(x.F(), g.F(), beta.F(), 1e-5, out var mn, out var vr); e.LayerNormBackward(go.F(), x.F(), g.F(), mn, vr, 1e-5, out _, out var gb); return gb; },
            e => { e.LayerNorm(x.D(), g.D(), beta.D(), 1e-5, out var mn, out var vr); e.LayerNormBackward(go.D(), x.D(), g.D(), mn, vr, 1e-5, out _, out var gb); return gb; }, ParityTol.Accum(2e-3), opMethod: "LayerNormBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("RMSNormBackward[4,64]", "norm-bwd",
            e => { e.RMSNorm(x.F(), g.F(), 1e-5, out var rms); return e.RMSNormBackward(go.F(), x.F(), g.F(), rms, 1e-5, out _); },
            e => { e.RMSNorm(x.D(), g.D(), 1e-5, out var rms); return e.RMSNormBackward(go.D(), x.D(), g.D(), rms, 1e-5, out _); }, ParityTol.Accum(2e-3), opMethod: "RMSNormBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        var gx = OpInput.Rand(1910, new[] { 2, 8, 4, 4 });
        var gg = OpInput.Rand(1911, new[] { 8 }, 0.5, 1.5);
        var gb = OpInput.Rand(1912, new[] { 8 }, -0.2, 0.2);
        var ggo = OpInput.Rand(1913, new[] { 2, 8, 4, 4 });
        yield return new OpCase("GroupNormBackward[2,8,4,4;g2]", "norm-bwd",
            e => { e.GroupNorm(gx.F(), 2, gg.F(), gb.F(), 1e-5, out var mn, out var vr); return e.GroupNormBackward(ggo.F(), gx.F(), 2, gg.F(), mn, vr, 1e-5, out _, out _); },
            e => { e.GroupNorm(gx.D(), 2, gg.D(), gb.D(), 1e-5, out var mn, out var vr); return e.GroupNormBackward(ggo.D(), gx.D(), 2, gg.D(), mn, vr, 1e-5, out _, out _); }, ParityTol.Accum(2e-3), opMethod: "GroupNormBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("InstanceNormBackward[2,8,4,4]", "norm-bwd",
            e => { e.InstanceNorm(gx.F(), gg.F(), gb.F(), 1e-5, out var mn, out var vr); return e.InstanceNormBackward(ggo.F(), gx.F(), gg.F(), mn, vr, 1e-5, out _, out _); },
            e => { e.InstanceNorm(gx.D(), gg.D(), gb.D(), 1e-5, out var mn, out var vr); return e.InstanceNormBackward(ggo.D(), gx.D(), gg.D(), mn, vr, 1e-5, out _, out _); }, ParityTol.Accum(2e-3), opMethod: "InstanceNormBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("BatchNormBackward[2,8,4,4]", "norm-bwd",
            e => { e.BatchNorm(gx.F(), gg.F(), gb.F(), 1e-5, out var mn, out var vr); return e.BatchNormBackward(ggo.F(), gx.F(), gg.F(), mn, vr, 1e-5, out _, out _); },
            e => { e.BatchNorm(gx.D(), gg.D(), gb.D(), 1e-5, out var mn, out var vr); return e.BatchNormBackward(ggo.D(), gx.D(), gg.D(), mn, vr, 1e-5, out _, out _); }, ParityTol.Accum(2e-3), opMethod: "BatchNormBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Conv / pool backward.
        yield return new OpCase("Conv2DBackwardKernel[go1,4,6,6;in1,3,8,8]", "conv",
            e => e.Conv2DBackwardKernel(OpInput.Rand(1920, new[] { 1, 4, 6, 6 }).F(), OpInput.Rand(1921, new[] { 1, 3, 8, 8 }).F(), new[] { 4, 3, 3, 3 }, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 }),
            e => e.Conv2DBackwardKernel(OpInput.Rand(1920, new[] { 1, 4, 6, 6 }).D(), OpInput.Rand(1921, new[] { 1, 3, 8, 8 }).D(), new[] { 4, 3, 3, 3 }, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 }), ParityTol.Accum(1e-3), opMethod: "Conv2DBackwardKernel", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("DepthwiseConv2DBackwardInput[1,4,8,8]", "conv",
            e => e.DepthwiseConv2DBackwardInput(OpInput.Rand(1922, new[] { 1, 4, 8, 8 }).F(), OpInput.Rand(1923, new[] { 4, 1, 3, 3 }).F(), new[] { 1, 4, 8, 8 }, new[] { 1, 1 }, new[] { 1, 1 }),
            e => e.DepthwiseConv2DBackwardInput(OpInput.Rand(1922, new[] { 1, 4, 8, 8 }).D(), OpInput.Rand(1923, new[] { 4, 1, 3, 3 }).D(), new[] { 1, 4, 8, 8 }, new[] { 1, 1 }, new[] { 1, 1 }), ParityTol.Accum(1e-3), opMethod: "DepthwiseConv2DBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("AvgPool3DBackward[1,2,2,2,2->1,2,4,4,4]", "pool",
            e => e.AvgPool3DBackward(OpInput.Rand(1924, new[] { 1, 2, 2, 2, 2 }).F(), new[] { 1, 2, 4, 4, 4 }, new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, new[] { 0, 0, 0 }),
            e => e.AvgPool3DBackward(OpInput.Rand(1924, new[] { 1, 2, 2, 2, 2 }).D(), new[] { 1, 2, 4, 4, 4 }, new[] { 2, 2, 2 }, new[] { 2, 2, 2 }, new[] { 0, 0, 0 }), ParityTol.Accum(1e-3), opMethod: "AvgPool3DBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        yield return new OpCase("GlobalMaxPool2D[1,2,8,8]", "pool", e => e.GlobalMaxPool2D(OpInput.Rand(1930, new[] { 1, 2, 8, 8 }).F()), e => e.GlobalMaxPool2D(OpInput.Rand(1930, new[] { 1, 2, 8, 8 }).D()), ParityTol.Exact, opMethod: "GlobalMaxPool2D");
        var pr = OpInput.Rand(1931, new[] { 4, 8 }); var tg = OpInput.Rand(1932, new[] { 4, 8 });
        yield return B("MseBackward", "loss-bwd", (e, u, v) => e.MseBackward(u, v), (e, u, v) => e.MseBackward(u, v), ParityTol.Ulp(8, 1e-6), pr, tg,
            graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    // Slice-scatter, clamp-tensor, nan-to-num, squash-backward.
    public static IEnumerable<OpCase> SliceScatterMisc()
    {
        var m = OpInput.Rand(1800, new[] { 4, 8 });
        yield return new OpCase("TensorClampTensor[4,8]", "arithmetic",
            e => e.TensorClampTensor(m.F(), OpInput.Rand(1801, new[] { 4, 8 }, -0.6, -0.4).F(), OpInput.Rand(1802, new[] { 4, 8 }, 0.4, 0.6).F()),
            e => e.TensorClampTensor(m.D(), OpInput.Rand(1801, new[] { 4, 8 }, -0.6, -0.4).D(), OpInput.Rand(1802, new[] { 4, 8 }, 0.4, 0.6).D()), ParityTol.Exact, opMethod: "TensorClampTensor");
        yield return U("TensorNanToNum", "arithmetic", (e, t) => e.TensorNanToNum(t, null, null, null), (e, t) => e.TensorNanToNum(t, null, null, null), ParityTol.Exact, OpInput.Rand(1803, new[] { 4, 8 }));

        yield return new OpCase("TensorSetSlice[4,8;<-2,4@1,2]", "shape",
            e => e.TensorSetSlice(m.F(), OpInput.Rand(1804, new[] { 2, 4 }).F(), new[] { 1, 2 }),
            e => e.TensorSetSlice(m.D(), OpInput.Rand(1804, new[] { 2, 4 }).D(), new[] { 1, 2 }), ParityTol.Exact, opMethod: "TensorSetSlice");
        yield return new OpCase("TensorSliceScatter[4,8;d1,2,4]", "shape",
            e => e.TensorSliceScatter(m.F(), OpInput.Rand(1805, new[] { 4, 4 }).F(), 1, 2, 4),
            e => e.TensorSliceScatter(m.D(), OpInput.Rand(1805, new[] { 4, 4 }).D(), 1, 2, 4), ParityTol.Exact, opMethod: "TensorSliceScatter");
        yield return new OpCase("TensorSelectScatter[4,8;d0,i1]", "shape",
            e => e.TensorSelectScatter(m.F(), OpInput.Rand(1806, new[] { 8 }).F(), 0, 1),
            e => e.TensorSelectScatter(m.D(), OpInput.Rand(1806, new[] { 8 }).D(), 0, 1), ParityTol.Exact, opMethod: "TensorSelectScatter");

        var sqi = OpInput.Rand(1807, new[] { 4, 8 });
        yield return new OpCase("TensorSquashBackward[4,8]", "activation-bwd",
            e => e.TensorSquashBackward(OpInput.Rand(1808, new[] { 4, 8 }).F(), sqi.F(), e.TensorSquash(sqi.F(), -1), -1),
            e => e.TensorSquashBackward(OpInput.Rand(1808, new[] { 4, 8 }).D(), sqi.D(), e.TensorSquash(sqi.D(), -1), -1), ParityTol.Accum(1e-3), opMethod: "TensorSquashBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
    }

    // Grid-sample, upsample3d/crop, depthwise-1d, conv/pool backward, IoU + CE losses.
    public static IEnumerable<OpCase> GridConvBwdLoss()
    {
        // FIXED (#775): standardized GridSample on PyTorch NCHW. CpuEngine.GridSample forward+backward
        // (GridSampleBackwardInput/Grid) rewritten NHWC->NCHW to match the already-NCHW GPU 2-arg forward.
        // input [N,C,H,W], grid [N,outH,outW,2] -> output [N,C,outH,outW]=32.
        yield return new OpCase("GridSample[1,2,4,4;g1,4,4,2]", "sample",
            e => e.GridSample(OpInput.Rand(1700, new[] { 1, 2, 4, 4 }).F(), OpInput.Rand(1701, new[] { 1, 4, 4, 2 }, -1.0, 1.0).F()),
            e => e.GridSample(OpInput.Rand(1700, new[] { 1, 2, 4, 4 }).D(), OpInput.Rand(1701, new[] { 1, 4, 4, 2 }, -1.0, 1.0).D()), ParityTol.Accum(1e-3), opMethod: "GridSample");
        yield return new OpCase("Upsample3D[1,2,2,2,2;2x2x2]", "shape",
            e => e.Upsample3D(OpInput.Rand(1702, new[] { 1, 2, 2, 2, 2 }).F(), 2, 2, 2),
            e => e.Upsample3D(OpInput.Rand(1702, new[] { 1, 2, 2, 2, 2 }).D(), 2, 2, 2), ParityTol.Exact, opMethod: "Upsample3D");
        yield return new OpCase("Crop[1,2,8,8;1,1,4,4]", "shape",
            e => e.Crop(OpInput.Rand(1703, new[] { 1, 2, 8, 8 }).F(), 1, 1, 4, 4),
            e => e.Crop(OpInput.Rand(1703, new[] { 1, 2, 8, 8 }).D(), 1, 1, 4, 4), ParityTol.Exact, opMethod: "Crop");
        yield return new OpCase("DepthwiseConv1D[1,4,16;k4,1,3]", "conv",
            e => e.DepthwiseConv1D(OpInput.Rand(1704, new[] { 1, 4, 16 }).F(), OpInput.Rand(1705, new[] { 4, 1, 3 }).F(), 1, 0),
            e => e.DepthwiseConv1D(OpInput.Rand(1704, new[] { 1, 4, 16 }).D(), OpInput.Rand(1705, new[] { 4, 1, 3 }).D(), 1, 0), ParityTol.Accum(1e-3), opMethod: "DepthwiseConv1D");

        yield return new OpCase("Conv2DBackwardInput[1,4,6,6->1,3,8,8]", "conv",
            e => e.Conv2DBackwardInput(OpInput.Rand(1710, new[] { 1, 4, 6, 6 }).F(), OpInput.Rand(1711, new[] { 4, 3, 3, 3 }).F(), new[] { 1, 3, 8, 8 }, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 }),
            e => e.Conv2DBackwardInput(OpInput.Rand(1710, new[] { 1, 4, 6, 6 }).D(), OpInput.Rand(1711, new[] { 4, 3, 3, 3 }).D(), new[] { 1, 3, 8, 8 }, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 }), ParityTol.Accum(1e-3), opMethod: "Conv2DBackwardInput", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("AvgPool2DBackward[1,2,4,4->1,2,8,8]", "pool",
            e => e.AvgPool2DBackward(OpInput.Rand(1712, new[] { 1, 2, 4, 4 }).F(), new[] { 1, 2, 8, 8 }, new[] { 2, 2 }, new[] { 2, 2 }),
            e => e.AvgPool2DBackward(OpInput.Rand(1712, new[] { 1, 2, 4, 4 }).D(), new[] { 1, 2, 8, 8 }, new[] { 2, 2 }, new[] { 2, 2 }), ParityTol.Accum(1e-3), opMethod: "AvgPool2DBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // IoU-family box losses (predicted vs target boxes [N,4]).
        var pb = OpInput.From(new double[] { 0, 0, 2, 2, 1, 1, 3, 4, 0, 1, 4, 3 }, new[] { 3, 4 });
        var tb = OpInput.From(new double[] { 0, 0, 2, 3, 1, 0, 3, 3, 1, 1, 5, 4 }, new[] { 3, 4 });
        yield return new OpCase("TensorIoULoss[3,4]", "loss", e => e.TensorIoULoss(pb.F(), tb.F()), e => e.TensorIoULoss(pb.D(), tb.D()), ParityTol.Accum(1e-3), opMethod: "TensorIoULoss");
        yield return new OpCase("TensorGIoULoss[3,4]", "loss", e => e.TensorGIoULoss(pb.F(), tb.F()), e => e.TensorGIoULoss(pb.D(), tb.D()), ParityTol.Accum(1e-3), opMethod: "TensorGIoULoss");
        yield return new OpCase("TensorDIoULoss[3,4]", "loss", e => e.TensorDIoULoss(pb.F(), tb.F()), e => e.TensorDIoULoss(pb.D(), tb.D()), ParityTol.Accum(1e-3), opMethod: "TensorDIoULoss");
        var logits = OpInput.Rand(1720, new[] { 4, 8 }, -3.0, 3.0);
        var ceTgt = OpInput.Rand(1721, new[] { 4, 8 }, 0.0, 1.0);
        yield return new OpCase("TensorCrossEntropyLoss[4,8]", "loss", e => e.TensorCrossEntropyLoss(logits.F(), ceTgt.F()), e => e.TensorCrossEntropyLoss(logits.D(), ceTgt.D()), ParityTol.Accum(1e-3), opMethod: "TensorCrossEntropyLoss");
    }

    // 1D pools, permute/slice/take, index-add, Tensor* pool/conv variants.
    public static IEnumerable<OpCase> SlicePoolTake()
    {
        var seq = OpInput.Rand(1600, new[] { 1, 4, 16 });
        yield return new OpCase("TensorAvgPool1D[1,4,16;k2s2]", "pool", e => e.TensorAvgPool1D(seq.F(), 2, 2), e => e.TensorAvgPool1D(seq.D(), 2, 2), ParityTol.Accum(1e-3), opMethod: "TensorAvgPool1D");
        yield return new OpCase("TensorMaxPool1D[1,4,16;k2s2]", "pool", e => e.TensorMaxPool1D(seq.F(), 2, 2), e => e.TensorMaxPool1D(seq.D(), 2, 2), ParityTol.Exact, opMethod: "TensorMaxPool1D");

        var t3 = OpInput.Rand(1601, new[] { 2, 3, 4 });
        yield return new OpCase("TensorPermute[2,3,4;201]", "shape", e => e.TensorPermute(t3.F(), new[] { 2, 0, 1 }), e => e.TensorPermute(t3.D(), new[] { 2, 0, 1 }), ParityTol.Exact, opMethod: "TensorPermute") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        var m = OpInput.Rand(1602, new[] { 4, 8 });
        yield return new OpCase("TensorSlice[4,8;s1,2;l2,4]", "shape", e => e.TensorSlice(m.F(), new[] { 1, 2 }, new[] { 2, 4 }), e => e.TensorSlice(m.D(), new[] { 1, 2 }, new[] { 2, 4 }), ParityTol.Exact, opMethod: "TensorSlice");
        yield return new OpCase("TensorSliceAxis[4,8;ax0,i1]", "shape", e => e.TensorSliceAxis(m.F(), 0, 1), e => e.TensorSliceAxis(m.D(), 0, 1), ParityTol.Exact, opMethod: "TensorSliceAxis");

        yield return new OpCase("TensorTake[4,8;idx5]", "index",
            e => e.TensorTake(m.F(), new Tensor<int>(new[] { 0, 7, 15, 20, 31 }, new[] { 5 })),
            e => e.TensorTake(m.D(), new Tensor<int>(new[] { 0, 7, 15, 20, 31 }, new[] { 5 })), ParityTol.Exact, opMethod: "TensorTake",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        {
            var tad = new int[32]; for (int i = 0; i < 32; i++) tad[i] = i % 8;
            yield return new OpCase("TensorTakeAlongDim[4,8;d1]", "index",
                e => e.TensorTakeAlongDim(m.F(), new Tensor<int>((int[])tad.Clone(), new[] { 4, 8 }), 1),
                e => e.TensorTakeAlongDim(m.D(), new Tensor<int>((int[])tad.Clone(), new[] { 4, 8 }), 1), ParityTol.Exact, opMethod: "TensorTakeAlongDim",
                graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        }
        yield return new OpCase("TensorIndexAdd[4,8;ax0]", "index",
            e => e.TensorIndexAdd(m.F(), 0, new Tensor<int>(new[] { 0, 2 }, new[] { 2 }), OpInput.Rand(1603, new[] { 2, 8 }).F()),
            e => e.TensorIndexAdd(m.D(), 0, new Tensor<int>(new[] { 0, 2 }, new[] { 2 }), OpInput.Rand(1603, new[] { 2, 8 }).D()), ParityTol.Ulp(4, 1e-6), opMethod: "TensorIndexAdd",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        var pool = OpInput.Rand(1610, new[] { 1, 2, 8, 8 });
        yield return new OpCase("TensorMaxPool2D[1,2,8,8;k2]", "pool", e => e.TensorMaxPool2D(pool.F(), 2), e => e.TensorMaxPool2D(pool.D(), 2), ParityTol.Exact, opMethod: "TensorMaxPool2D");
        yield return new OpCase("TensorAvgPool2D[1,2,8,8;k2]", "pool", e => e.TensorAvgPool2D(pool.F(), 2), e => e.TensorAvgPool2D(pool.D(), 2), ParityTol.Accum(1e-3), opMethod: "TensorAvgPool2D");
        yield return new OpCase("TensorConv2D[1,3,8,8;k4,3,3,3]", "conv",
            e => e.TensorConv2D(OpInput.Rand(1611, new[] { 1, 3, 8, 8 }).F(), OpInput.Rand(1612, new[] { 4, 3, 3, 3 }).F(), 1, 0, 1),
            e => e.TensorConv2D(OpInput.Rand(1611, new[] { 1, 3, 8, 8 }).D(), OpInput.Rand(1612, new[] { 4, 3, 3, 3 }).D(), 1, 0, 1), ParityTol.Accum(1e-3), opMethod: "TensorConv2D");
    }

    // Special functions, attention, batchnorm.
    public static IEnumerable<OpCase> SpecialAttnNorm()
    {
        var s = new[] { 4, 8 };
        yield return U("TensorI1", "arithmetic", (e, t) => e.TensorI1(t), (e, t) => e.TensorI1(t), ParityTol.Ulp(256, 1e-5), OpInput.Rand(1500, s, -2.0, 2.0));
        yield return U("TensorI0e", "arithmetic", (e, t) => e.TensorI0e(t), (e, t) => e.TensorI0e(t), ParityTol.Ulp(256, 1e-5), OpInput.Rand(1501, s, -2.0, 2.0));
        yield return U("TensorI1e", "arithmetic", (e, t) => e.TensorI1e(t), (e, t) => e.TensorI1e(t), ParityTol.Ulp(256, 1e-5), OpInput.Rand(1502, s, -2.0, 2.0));
        yield return B("TensorLogAddExp2", "arithmetic", (e, u, v) => e.TensorLogAddExp2(u, v), (e, u, v) => e.TensorLogAddExp2(u, v), ParityTol.Ulp(64, 1e-6), OpInput.Rand(1503, s), OpInput.Rand(1504, s));
        yield return B("TensorNextAfter", "arithmetic", (e, u, v) => e.TensorNextAfter(u, v), (e, u, v) => e.TensorNextAfter(u, v), ParityTol.Ulp(2, 1e-30), OpInput.Rand(1505, s), OpInput.Rand(1506, s));
        yield return B("TensorXlog1py", "arithmetic", (e, u, v) => e.TensorXlog1py(u, v), (e, u, v) => e.TensorXlog1py(u, v), ParityTol.Ulp(64, 1e-6), OpInput.Rand(1507, s), OpInput.RandPositive(1508, s, 0.1, 4.0));
        yield return new OpCase("TensorPolygamma[n1;4,8]", "arithmetic", e => e.TensorPolygamma(1, OpInput.RandPositive(1509, s, 0.5, 4.0).F()), e => e.TensorPolygamma(1, OpInput.RandPositive(1509, s, 0.5, 4.0).D()), ParityTol.Ulp(512, 1e-4), opMethod: "TensorPolygamma");
        {
            var xe = new int[32]; for (int k = 0; k < 32; k++) xe[k] = (k % 5) - 2;
            yield return new OpCase("TensorLdexp[4,8]", "arithmetic",
                e => e.TensorLdexp(OpInput.Rand(1510, s).F(), new Tensor<int>((int[])xe.Clone(), s)),
                e => e.TensorLdexp(OpInput.Rand(1510, s).D(), new Tensor<int>((int[])xe.Clone(), s)), ParityTol.Ulp(2, 1e-6), opMethod: "TensorLdexp",
                graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);
        }

        // Scaled dot-product attention (Q,K,V same shape).
        var qq = OpInput.Rand(1520, new[] { 4, 8 });
        var kk = OpInput.Rand(1521, new[] { 4, 8 });
        var vv = OpInput.Rand(1522, new[] { 4, 8 });
        yield return new OpCase("TensorScaledDotProductAttention[4,8]", "attention", e => e.TensorScaledDotProductAttention(qq.F(), kk.F(), vv.F()), e => e.TensorScaledDotProductAttention(qq.D(), kk.D(), vv.D()), ParityTol.Accum(1e-3), opMethod: "TensorScaledDotProductAttention");

        // BatchNorm (train stats) + inference (given stats).
        var bx = OpInput.Rand(1530, new[] { 2, 4, 4, 4 });
        var bg = OpInput.Rand(1531, new[] { 4 }, 0.5, 1.5);
        var bb = OpInput.Rand(1532, new[] { 4 }, -0.2, 0.2);
        yield return new OpCase("BatchNorm[2,4,4,4]", "norm", e => { var y = e.BatchNorm(bx.F(), bg.F(), bb.F(), 1e-5, out _, out _); return y; }, e => { var y = e.BatchNorm(bx.D(), bg.D(), bb.D(), 1e-5, out _, out _); return y; }, ParityTol.Accum(1e-3), opMethod: "BatchNorm");
        var bm = OpInput.Rand(1533, new[] { 4 }, -0.5, 0.5);
        var bvv = OpInput.Rand(1534, new[] { 4 }, 0.5, 1.5);
        yield return new OpCase("BatchNormInference[2,4,4,4]", "norm", e => e.BatchNormInference(bx.F(), bg.F(), bb.F(), bm.F(), bvv.F(), 1e-5), e => e.BatchNormInference(bx.D(), bg.D(), bb.D(), bm.D(), bvv.D(), 1e-5), ParityTol.Accum(1e-3), opMethod: "BatchNormInference");
    }

    // Conv-transpose, fused-linear, adaptive/3D pooling, batch-outer, linspace.
    public static IEnumerable<OpCase> ConvPoolLinear()
    {
        yield return new OpCase("ConvTranspose2D[1,4,4,4;k4,8,2,2;s2]", "conv",
            e => e.ConvTranspose2D(OpInput.Rand(1400, new[] { 1, 4, 4, 4 }).F(), OpInput.Rand(1401, new[] { 4, 8, 2, 2 }).F(), new[] { 2, 2 }, new[] { 0, 0 }, new[] { 0, 0 }),
            e => e.ConvTranspose2D(OpInput.Rand(1400, new[] { 1, 4, 4, 4 }).D(), OpInput.Rand(1401, new[] { 4, 8, 2, 2 }).D(), new[] { 2, 2 }, new[] { 0, 0 }, new[] { 0, 0 }), ParityTol.Accum(1e-3), opMethod: "ConvTranspose2D");

        var lin = OpInput.Rand(1410, new[] { 4, 8 });
        var w = OpInput.Rand(1411, new[] { 8, 6 }); // [in, out] — FusedLinear does input·weight
        var bias = OpInput.Rand(1412, new[] { 6 });
        yield return new OpCase("FusedLinearReLU[4,8;w8,6]", "matmul", e => e.FusedLinearReLU(lin.F(), w.F(), bias.F()), e => e.FusedLinearReLU(lin.D(), w.D(), bias.D()), ParityTol.Accum(1e-3), opMethod: "FusedLinearReLU")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("FusedLinearGELU[4,8;w8,6]", "matmul", e => e.FusedLinearGELU(lin.F(), w.F(), bias.F()), e => e.FusedLinearGELU(lin.D(), w.D(), bias.D()), ParityTol.Accum(1e-3), opMethod: "FusedLinearGELU")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        var pool = OpInput.Rand(1420, new[] { 1, 2, 8, 8 });
        yield return new OpCase("AdaptiveAvgPool2D[1,2,8,8->4,4]", "pool", e => e.AdaptiveAvgPool2D(pool.F(), 4, 4), e => e.AdaptiveAvgPool2D(pool.D(), 4, 4), ParityTol.Accum(1e-3), opMethod: "AdaptiveAvgPool2D");
        yield return new OpCase("TensorAdaptiveMaxPool2D[1,2,8,8->4,4]", "pool", e => e.TensorAdaptiveMaxPool2D(pool.F(), new[] { 4, 4 }), e => e.TensorAdaptiveMaxPool2D(pool.D(), new[] { 4, 4 }), ParityTol.Exact, opMethod: "TensorAdaptiveMaxPool2D");
        var pool3 = OpInput.Rand(1421, new[] { 1, 2, 4, 4, 4 });
        yield return new OpCase("AvgPool3D[1,2,4,4,4;k2]", "pool", e => e.AvgPool3D(pool3.F(), 2), e => e.AvgPool3D(pool3.D(), 2), ParityTol.Accum(1e-3), opMethod: "AvgPool3D");
        yield return new OpCase("MaxPool3D[1,2,4,4,4;k2]", "pool", e => e.MaxPool3D(pool3.F(), 2), e => e.MaxPool3D(pool3.D(), 2), ParityTol.Exact, opMethod: "MaxPool3D");

        var batchOuterA = OpInput.Rand(1430, new[] { 4, 3 });
        var batchOuterB = OpInput.Rand(1431, new[] { 4, 5 });
        yield return new OpCase("TensorBatchOuterProduct[4,3]", "matmul",
            e => e.TensorBatchOuterProduct(batchOuterA.F(), batchOuterB.F()),
            e => e.TensorBatchOuterProduct(batchOuterA.D(), batchOuterB.D()),
            ParityTol.Ulp(2, 1e-6), opMethod: "TensorBatchOuterProduct")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("TensorLinspace[0,1,8]", "misc", e => e.TensorLinspace<float>(0f, 1f, 8), e => e.TensorLinspace<double>(0.0, 1.0, 8), ParityTol.Ulp(4, 1e-6), opMethod: "TensorLinspace", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);
    }

    // Scatter-reduce, top-k, more activations/losses, positional encoding, einsum.
    public static IEnumerable<OpCase> ScatterSoftmaxMisc()
    {
        var src = OpInput.Rand(1300, new[] { 4, 8 });
        var sidx = new int[32]; for (int k = 0; k < 32; k++) sidx[k] = k % 6;
        Tensor<int> Idx() => new Tensor<int>((int[])sidx.Clone(), new[] { 4, 8 });
        yield return new OpCase("ScatterMean[4,8->6,8]", "index", e => { var y = e.ScatterMean(src.F(), Idx(), out _, 0, 6); return y; }, e => { var y = e.ScatterMean(src.D(), Idx(), out _, 0, 6); return y; }, ParityTol.Ulp(16, 1e-6), opMethod: "ScatterMean",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousOutput,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        // ScatterMax left pending: it fills unmapped output positions with -inf (empty-group max
        // sentinel), which the harness's finiteness check rejects; needs a spec that guarantees full
        // output coverage under the exact scatter-dim semantics.
        yield return new OpCase("ScatterSoftmax[4,8]", "index", e => e.ScatterSoftmax(src.F(), Idx(), 0, 6), e => e.ScatterSoftmax(src.D(), Idx(), 0, 6), ParityTol.Accum(1e-3), opMethod: "ScatterSoftmax",
            graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);

        yield return new OpCase("TensorTopK[4,8;k3,ax1]", "reduction", e => { var y = e.TensorTopK(src.F(), 3, 1, out _); return y; }, e => { var y = e.TensorTopK(src.D(), 3, 1, out _); return y; }, ParityTol.Exact, opMethod: "TensorTopK",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousOutput)
        { GraphCaptureRecordsMixedSignature = true };

        var a = OpInput.Rand(1310, new[] { 4, 8 }, -4.0, 4.0);
        yield return U("TensorSELU", "activation", (e, t) => e.TensorSELU(t), (e, t) => e.TensorSELU(t), ParityTol.Ulp(64, 1e-6), a);
        yield return new OpCase("TensorPReLU[4,8]", "activation", e => e.TensorPReLU(a.F(), OpInput.Rand(1311, new[] { 8 }, 0.1, 0.5).F()), e => e.TensorPReLU(a.D(), OpInput.Rand(1311, new[] { 8 }, 0.1, 0.5).D()), ParityTol.Ulp(4, 1e-6), opMethod: "TensorPReLU");
        yield return new OpCase("TensorRReLU[4,8;eval]", "activation", e => e.TensorRReLU(a.F(), 0.125, 0.333, false), e => e.TensorRReLU(a.D(), 0.125, 0.333, false), ParityTol.Exact, opMethod: "TensorRReLU");
        yield return new OpCase("TensorRReLU[4,8;train;seeded-exact]", "activation", e => e.TensorRReLU(a.F(), 0.125, 0.333, true, 4242), e => e.TensorRReLU(a.D(), 0.125, 0.333, true, 4242), ParityTol.Exact, opMethod: "TensorRReLU");
        yield return new OpCase("TensorSquash[4,8]", "activation", e => e.TensorSquash(OpInput.Rand(1312, new[] { 4, 8 }).F(), -1), e => e.TensorSquash(OpInput.Rand(1312, new[] { 4, 8 }).D(), -1), ParityTol.Accum(1e-3), opMethod: "TensorSquash");
        yield return new OpCase("SphericalSoftmax[4,8]", "activation", e => e.SphericalSoftmax(OpInput.Rand(1313, new[] { 4, 8 }, -3.0, 3.0).F(), -1), e => e.SphericalSoftmax(OpInput.Rand(1313, new[] { 4, 8 }, -3.0, 3.0).D(), -1), ParityTol.Accum(1e-3), opMethod: "SphericalSoftmax");

        var pred = OpInput.Rand(1320, new[] { 4, 8 }, 0.05, 0.95);
        var tgt = OpInput.Rand(1321, new[] { 4, 8 }, 0.0, 1.0);
        yield return new OpCase("TensorBinaryCrossEntropy[4,8]", "loss", e => e.TensorBinaryCrossEntropy(pred.F(), tgt.F(), 1e-7f), e => e.TensorBinaryCrossEntropy(pred.D(), tgt.D(), 1e-7), ParityTol.Accum(1e-3), opMethod: "TensorBinaryCrossEntropy");
        var cosineLossA = OpInput.Rand(1322, new[] { 4, 8 });
        var cosineLossB = OpInput.Rand(1323, new[] { 4, 8 });
        yield return new OpCase("TensorCosineSimilarityLoss[4,8]", "loss",
            e => e.TensorCosineSimilarityLoss(cosineLossA.F(), cosineLossB.F()),
            e => e.TensorCosineSimilarityLoss(cosineLossA.D(), cosineLossB.D()),
            ParityTol.Accum(1e-3), opMethod: "TensorCosineSimilarityLoss")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        yield return new OpCase("PositionalEncoding[4,3;f4]", "misc", e => e.PositionalEncoding(OpInput.Rand(1330, new[] { 4, 3 }).F(), 4), e => e.PositionalEncoding(OpInput.Rand(1330, new[] { 4, 3 }).D(), 4), ParityTol.Ulp(64, 1e-6), opMethod: "PositionalEncoding");
        yield return new OpCase("TensorEinsum[ij,jk->ik]", "matmul", e => e.TensorEinsum("ij,jk->ik", OpInput.Rand(1340, new[] { 4, 8 }).F(), OpInput.Rand(1341, new[] { 8, 6 }).F()), e => e.TensorEinsum("ij,jk->ik", OpInput.Rand(1340, new[] { 4, 8 }).D(), OpInput.Rand(1341, new[] { 8, 6 }).D()), ParityTol.Accum(1e-3), opMethod: "TensorEinsum");
    }

    // Native math, audio features, and bounding-box ops.
    public static IEnumerable<OpCase> NativeAudioBox()
    {
        var s = new[] { 4, 8 };
        var x = OpInput.Rand(1200, s, -4.0, 4.0);
        yield return U("NativeExp", "arithmetic", (e, t) => e.NativeExp(t), (e, t) => e.NativeExp(t), ParityTol.Ulp(64, 1e-6), x);
        yield return U("NativeTanh", "arithmetic", (e, t) => e.NativeTanh(t), (e, t) => e.NativeTanh(t), ParityTol.Ulp(16, 1e-6), x);
        yield return B("NativeAtan2", "arithmetic", (e, u, v) => e.NativeAtan2(u, v), (e, u, v) => e.NativeAtan2(u, v), ParityTol.Ulp(64, 1e-6), x, OpInput.Rand(1201, s));
        yield return U("NativeNormalizeRows", "norm", (e, t) => e.NativeNormalizeRows(t, false), (e, t) => e.NativeNormalizeRows(t, false), ParityTol.Accum(1e-3), OpInput.Rand(1202, s));

        yield return U("AmplitudeToDB", "audio", (e, t) => e.AmplitudeToDB(t, 1e-10f, null), (e, t) => e.AmplitudeToDB(t, 1e-10f, null), ParityTol.Ulp(256, 1e-4), OpInput.RandPositive(1210, s, 0.1, 4.0));
        yield return U("ComputeDeltas", "audio", (e, t) => e.ComputeDeltas(t, 5), (e, t) => e.ComputeDeltas(t, 5), ParityTol.Accum(1e-3), OpInput.Rand(1211, new[] { 4, 16 }));
        yield return new OpCase("CreateWindow[hann;16]", "audio", e => e.CreateWindow<float>("hann", 16), e => e.CreateWindow<double>("hann", 16), ParityTol.Ulp(64, 1e-6), opMethod: "CreateWindow", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        // Bounding boxes [x1,y1,x2,y2] with positive extent.
        var boxA = OpInput.From(new double[] { 0, 0, 2, 2, 1, 1, 3, 4, 0, 1, 5, 3 }, new[] { 3, 4 });
        var boxB = OpInput.From(new double[] { 0, 0, 2, 3, 2, 2, 4, 5 }, new[] { 2, 4 });
        yield return new OpCase("BoxArea[3,4]", "box", e => e.BoxArea(boxA.F()), e => e.BoxArea(boxA.D()), ParityTol.Ulp(4, 1e-6), opMethod: "BoxArea");
        yield return new OpCase("BoxIou[3,4x2,4]", "box", e => e.BoxIou(boxA.F(), boxB.F()), e => e.BoxIou(boxA.D(), boxB.D()), ParityTol.Accum(1e-3), opMethod: "BoxIou");
        yield return new OpCase("GeneralizedBoxIou[3,4x2,4]", "box", e => e.GeneralizedBoxIou(boxA.F(), boxB.F()), e => e.GeneralizedBoxIou(boxA.D(), boxB.D()), ParityTol.Accum(1e-3), opMethod: "GeneralizedBoxIou");

        // Distances / kernels.
        yield return B("PairwiseDistance", "reduction", (e, u, v) => e.PairwiseDistance(u, v), (e, u, v) => e.PairwiseDistance(u, v), ParityTol.Accum(1e-3), OpInput.Rand(1220, s), OpInput.Rand(1221, s));
        yield return B("PairwiseDistanceSquared", "reduction", (e, u, v) => e.PairwiseDistanceSquared(u, v), (e, u, v) => e.PairwiseDistanceSquared(u, v), ParityTol.Accum(1e-3), OpInput.Rand(1222, s), OpInput.Rand(1223, s));
        yield return new OpCase("RBFKernel[4,8;c3]", "kernel", e => e.RBFKernel(OpInput.Rand(1230, s).F(), OpInput.Rand(1231, new[] { 3, 8 }).F(), OpInput.Rand(1232, new[] { 3 }, 0.5, 1.5).F()), e => e.RBFKernel(OpInput.Rand(1230, s).D(), OpInput.Rand(1231, new[] { 3, 8 }).D(), OpInput.Rand(1232, new[] { 3 }, 0.5, 1.5).D()), ParityTol.Accum(1e-3), opMethod: "RBFKernel")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
    }

    // Gather/scatter (int-index), complex-magnitude, histogram, and audio resample.
    public static IEnumerable<OpCase> IndexComplexAudio()
    {
        // torch.gather: out[i][j] = source[indices[i][j]][j]; indices same shape as output.
        var gidx = new int[32]; for (int k = 0; k < 32; k++) gidx[k] = k % 4;
        yield return new OpCase("TensorGather[4,8;ax0]", "index",
            e => e.TensorGather(OpInput.Rand(1100, new[] { 4, 8 }).F(), new Tensor<int>((int[])gidx.Clone(), new[] { 4, 8 }), 0),
            e => e.TensorGather(OpInput.Rand(1100, new[] { 4, 8 }).D(), new Tensor<int>((int[])gidx.Clone(), new[] { 4, 8 }), 0), ParityTol.Exact, opMethod: "TensorGather",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);

        // ScatterAdd: order-independent sum into a [6,8] output.
        var sidx = new int[32]; for (int k = 0; k < 32; k++) sidx[k] = k % 6;
        yield return new OpCase("ScatterAdd[4,8->6,8;d0]", "index",
            e => e.ScatterAdd(OpInput.Rand(1101, new[] { 4, 8 }).F(), new Tensor<int>((int[])sidx.Clone(), new[] { 4, 8 }), 0, 6),
            e => e.ScatterAdd(OpInput.Rand(1101, new[] { 4, 8 }).D(), new Tensor<int>((int[])sidx.Clone(), new[] { 4, 8 }), 0, 6), ParityTol.Ulp(8, 1e-6), opMethod: "ScatterAdd")
        {
            GraphCaptureExpectation = GraphCaptureExpectation.HeterogeneousInput,
            GraphCaptureSignatureOverload = GraphCaptureSignatureOverload.ScatterAdd_Tensor_T_Tensor_Int32_Int32_Nullable_Int32
        };

        var scatterInput = OpInput.Rand(1102, new[] { 4, 8 });
        var scatterValues = OpInput.Rand(1103, new[] { 4, 8 });
        // This overload takes a one-dimensional index vector for the selected axis; values keeps
        // the input rank and substitutes indices.Length at that axis. Repeat index 1 to exercise
        // accumulation rather than only validating a gather-shaped no-op case.
        var scatterIndices = new[] { 0, 1, 1, 3 };
        yield return new OpCase("ScatterAdd[4,8;values;d0]", "index",
            e => e.ScatterAdd(scatterInput.F(), new Tensor<int>((int[])scatterIndices.Clone(), new[] { 4 }), scatterValues.F(), 0),
            e => e.ScatterAdd(scatterInput.D(), new Tensor<int>((int[])scatterIndices.Clone(), new[] { 4 }), scatterValues.D(), 0),
            ParityTol.Ulp(8, 1e-6), opMethod: "ScatterAdd",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.ScatterAdd_Tensor_T_Tensor_Int32_Tensor_T_Int32);

        // Complex magnitude squared from separate real/imag tensors.
        var re = OpInput.Rand(1110, new[] { 4, 8 });
        var im = OpInput.Rand(1111, new[] { 4, 8 });
        yield return new OpCase("ComplexMagnitudeSquared[4,8]", "complex",
            e => e.ComplexMagnitudeSquared(re.F(), im.F()), e => e.ComplexMagnitudeSquared(re.D(), im.D()), ParityTol.Ulp(4, 1e-6), opMethod: "ComplexMagnitudeSquared");

        // Histogram counts (integer-valued → exact).
        yield return new OpCase("TensorHistc[4,8;b5]", "reduction",
            e => e.TensorHistc(OpInput.Rand(1120, new[] { 4, 8 }).F(), 5, -1f, 1f),
            e => e.TensorHistc(OpInput.Rand(1120, new[] { 4, 8 }).D(), 5, -1.0, 1.0), ParityTol.Exact, opMethod: "TensorHistc");

        // Audio resample (accumulation).
        yield return new OpCase("Resample[1,16;16->8]", "audio",
            e => e.Resample(OpInput.Rand(1130, new[] { 1, 16 }).F(), 16, 8),
            e => e.Resample(OpInput.Rand(1130, new[] { 1, 16 }).D(), 16, 8), ParityTol.Accum(1e-3), opMethod: "Resample");
    }

    // Padding, unfold, distances, diagonal/linalg, and reduction-backward ops.
    public static IEnumerable<OpCase> PadDistDiag()
    {
        var img = OpInput.Rand(1000, new[] { 1, 2, 4, 4 });
        yield return new OpCase("Pad[1,2,4,4;1111]", "shape", e => e.Pad(img.F(), 1, 1, 1, 1, 0f), e => e.Pad(img.D(), 1, 1, 1, 1, 0.0), ParityTol.Exact, opMethod: "Pad");
        var m = OpInput.Rand(1001, new[] { 4, 8 });
        yield return new OpCase("TensorConstantPad[4,8;1111]", "shape", e => e.TensorConstantPad(m.F(), new[] { 1, 1, 1, 1 }, 0f), e => e.TensorConstantPad(m.D(), new[] { 1, 1, 1, 1 }, 0.0), ParityTol.Exact, opMethod: "TensorConstantPad");
        yield return new OpCase("TensorUnfold[4,8;d1,4,2]", "shape", e => e.TensorUnfold(m.F(), 1, 4, 2), e => e.TensorUnfold(m.D(), 1, 4, 2), ParityTol.Exact, opMethod: "TensorUnfold");
        // FIXED (#775): GPU im2col wrote the transposed [batch, L, C*kH*kW] layout; CpuEngine.Unfold is
        // [batch, C*kH*kW, L]. Kernel now writes [patchSize, L] so the columns match the CPU convention.
        yield return new OpCase("Unfold[1,3,8,8;k3,3]", "shape",
            e => e.Unfold(OpInput.Rand(1002, new[] { 1, 3, 8, 8 }).F(), new[] { 3, 3 }, new[] { 1, 1 }, new[] { 0, 0 }),
            e => e.Unfold(OpInput.Rand(1002, new[] { 1, 3, 8, 8 }).D(), new[] { 3, 3 }, new[] { 1, 1 }, new[] { 0, 0 }), ParityTol.Exact, opMethod: "Unfold");

        var r = OpInput.Rand(1010, new[] { 4, 32 });
        yield return new OpCase("ReduceLogVariance[4,32;ax1]", "reduction", e => e.ReduceLogVariance(r.F(), new[] { 1 }, false, 1e-8), e => e.ReduceLogVariance(r.D(), new[] { 1 }, false, 1e-8), ParityTol.Accum(1e-3), opMethod: "ReduceLogVariance")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("ReduceMeanBackward[4,1->4,8]", "reduction",
            e => e.ReduceMeanBackward(OpInput.Rand(1011, new[] { 4, 1 }).F(), new[] { 4, 8 }, new[] { 1 }),
            e => e.ReduceMeanBackward(OpInput.Rand(1011, new[] { 4, 1 }).D(), new[] { 4, 8 }, new[] { 1 }), ParityTol.Ulp(4, 1e-6), opMethod: "ReduceMeanBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("TensorLogCumSumExp[4,32;ax1]", "reduction", e => e.TensorLogCumSumExp(r.F(), 1), e => e.TensorLogCumSumExp(r.D(), 1), ParityTol.Accum(1e-3), opMethod: "TensorLogCumSumExp");
        yield return new OpCase("TensorCumMin[4,32;ax1]", "reduction", e => e.TensorCumMin(r.F(), 1), e => e.TensorCumMin(r.D(), 1), ParityTol.Exact, opMethod: "TensorCumMin");

        yield return new OpCase("TensorPDist[4,8]", "reduction", e => e.TensorPDist(OpInput.Rand(1020, new[] { 4, 8 }).F(), 2.0), e => e.TensorPDist(OpInput.Rand(1020, new[] { 4, 8 }).D(), 2.0), ParityTol.Accum(1e-3), opMethod: "TensorPDist");
        yield return new OpCase("TensorCDist[3,8x4,8]", "reduction", e => e.TensorCDist(OpInput.Rand(1021, new[] { 3, 8 }).F(), OpInput.Rand(1022, new[] { 4, 8 }).F(), 2.0), e => e.TensorCDist(OpInput.Rand(1021, new[] { 3, 8 }).D(), OpInput.Rand(1022, new[] { 4, 8 }).D(), 2.0), ParityTol.Accum(1e-3), opMethod: "TensorCDist");

        var sq = OpInput.Rand(1030, new[] { 4, 4 });
        yield return new OpCase("TensorDiagonal[4,4]", "linalg", e => e.TensorDiagonal(sq.F()), e => e.TensorDiagonal(sq.D()), ParityTol.Exact, opMethod: "TensorDiagonal")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("TensorDiagEmbed[4]", "linalg", e => e.TensorDiagEmbed(OpInput.Rand(1031, new[] { 4 }).F(), 0), e => e.TensorDiagEmbed(OpInput.Rand(1031, new[] { 4 }).D(), 0), ParityTol.Exact, opMethod: "TensorDiagEmbed");
        yield return new OpCase("TensorBlockDiag[2x2,2]", "linalg", e => e.TensorBlockDiag(new[] { OpInput.Rand(1032, new[] { 2, 2 }).F(), OpInput.Rand(1033, new[] { 2, 2 }).F() }), e => e.TensorBlockDiag(new[] { OpInput.Rand(1032, new[] { 2, 2 }).D(), OpInput.Rand(1033, new[] { 2, 2 }).D() }), ParityTol.Exact, opMethod: "TensorBlockDiag");
        yield return new OpCase("TensorCross[4,3]", "linalg", e => e.TensorCross(OpInput.Rand(1034, new[] { 4, 3 }).F(), OpInput.Rand(1035, new[] { 4, 3 }).F(), -1), e => e.TensorCross(OpInput.Rand(1034, new[] { 4, 3 }).D(), OpInput.Rand(1035, new[] { 4, 3 }).D(), -1), ParityTol.Ulp(8, 1e-6), opMethod: "TensorCross");
        yield return new OpCase("TensorMultiDot[4,8.8,6.6,5]", "matmul", e => e.TensorMultiDot(new[] { OpInput.Rand(1036, new[] { 4, 8 }).F(), OpInput.Rand(1037, new[] { 8, 6 }).F(), OpInput.Rand(1038, new[] { 6, 5 }).F() }), e => e.TensorMultiDot(new[] { OpInput.Rand(1036, new[] { 4, 8 }).D(), OpInput.Rand(1037, new[] { 8, 6 }).D(), OpInput.Rand(1038, new[] { 6, 5 }).D() }), ParityTol.Accum(1e-3), opMethod: "TensorMultiDot");
        yield return new OpCase("TensorNormalize[4,8;ax1]", "norm", e => e.TensorNormalize(m.F(), 1, 1e-8f), e => e.TensorNormalize(m.D(), 1, 1e-8), ParityTol.Accum(1e-3), opMethod: "TensorNormalize");
    }

    // Gated activations, softmax variants, one-hot/eye, upsample/pixelshuffle, cosine-sim, stopgrad.
    public static IEnumerable<OpCase> GatedMisc()
    {
        var glu = OpInput.Rand(900, new[] { 4, 16 });
        yield return new OpCase("GLU[4,16]", "activation", e => e.GLU(glu.F(), -1), e => e.GLU(glu.D(), -1), ParityTol.Ulp(16, 1e-6), opMethod: "GLU");
        yield return new OpCase("GeGLU[4,16]", "activation", e => e.GeGLU(glu.F(), -1), e => e.GeGLU(glu.D(), -1), ParityTol.Ulp(256, 2e-5), opMethod: "GeGLU");
        yield return new OpCase("SwiGLU[4,16]", "activation", e => e.SwiGLU(glu.F(), -1), e => e.SwiGLU(glu.D(), -1), ParityTol.Ulp(64, 1e-6), opMethod: "SwiGLU");
        yield return new OpCase("ReGLU[4,16]", "activation", e => e.ReGLU(glu.F(), -1), e => e.ReGLU(glu.D(), -1), ParityTol.Ulp(2, 1e-6), opMethod: "ReGLU");

        var sm = OpInput.Rand(901, new[] { 4, 16 }, -4.0, 4.0);
        yield return new OpCase("Sparsemax[4,16]", "activation", e => e.Sparsemax(sm.F(), -1), e => e.Sparsemax(sm.D(), -1), ParityTol.Accum(1e-3), opMethod: "Sparsemax");
        yield return new OpCase("TaylorSoftmax[4,16]", "activation", e => e.TaylorSoftmax(sm.F(), 2, -1), e => e.TaylorSoftmax(sm.D(), 2, -1), ParityTol.Accum(1e-3), opMethod: "TaylorSoftmax");

        yield return new OpCase("TensorOneHot[idx4;d5]", "index",
            e => e.TensorOneHot<float>(new Tensor<int>(new[] { 0, 3, 1, 4 }, new[] { 4 }), 5),
            e => e.TensorOneHot<double>(new Tensor<int>(new[] { 0, 3, 1, 4 }, new[] { 4 }), 5), ParityTol.Exact, opMethod: "TensorOneHot", graphCaptureExpectation: GraphCaptureExpectation.HeterogeneousInput);
        yield return new OpCase("TensorEye[5]", "shape", e => e.TensorEye<float>(5), e => e.TensorEye<double>(5), ParityTol.Exact, opMethod: "TensorEye", graphCaptureExpectation: GraphCaptureExpectation.InputIndependent);

        var img = OpInput.Rand(902, new[] { 1, 2, 4, 4 });
        yield return new OpCase("Upsample[1,2,4,4;2x2]", "shape", e => e.Upsample(img.F(), 2, 2), e => e.Upsample(img.D(), 2, 2), ParityTol.Exact, opMethod: "Upsample");
        var ps = OpInput.Rand(903, new[] { 1, 4, 4, 4 });
        yield return new OpCase("PixelShuffle[1,4,4,4;2]", "shape", e => e.PixelShuffle(ps.F(), 2), e => e.PixelShuffle(ps.D(), 2), ParityTol.Exact, opMethod: "PixelShuffle");

        var cx = OpInput.Rand(904, new[] { 4, 8 });
        var cy = OpInput.Rand(905, new[] { 4, 8 });
        yield return new OpCase("TensorCosineSimilarity[4,8]", "reduction", e => e.TensorCosineSimilarity(cx.F(), cy.F(), -1, 1e-8), e => e.TensorCosineSimilarity(cx.D(), cy.D(), -1, 1e-8), ParityTol.Accum(1e-3), opMethod: "TensorCosineSimilarity");
        yield return U("StopGradient", "shape", (e, t) => e.StopGradient(t), (e, t) => e.StopGradient(t), ParityTol.Exact, OpInput.Rand(906, new[] { 4, 64 }));
    }

    // More binary/scalar math, unary special functions, shape movement, and cumulative ops.
    public static IEnumerable<OpCase> MoreMathShape()
    {
        var s = new[] { 4, 64 };
        var a = OpInput.Rand(800, s);
        var b = OpInput.Rand(801, s);
        var ypos = OpInput.Rand(802, s, 0.3, 4.0);
        var bnz = OpInput.Rand(803, s, 0.5, 2.0);

        yield return B("TensorXlogy", "arithmetic", (e, u, v) => e.TensorXlogy(u, v), (e, u, v) => e.TensorXlogy(u, v), ParityTol.Ulp(64, 1e-6), a, ypos);
        yield return B("TensorFloatPower", "arithmetic", (e, u, v) => e.TensorFloatPower(u, v), (e, u, v) => e.TensorFloatPower(u, v), ParityTol.Ulp(256, 1e-5), ypos, OpInput.Rand(804, s, 0.5, 2.5));
        yield return B("TensorFmod", "arithmetic", (e, u, v) => e.TensorFmod(u, v), (e, u, v) => e.TensorFmod(u, v), ParityTol.Ulp(8, 1e-6), a, bnz);
        yield return B("TensorRemainder", "arithmetic", (e, u, v) => e.TensorRemainder(u, v), (e, u, v) => e.TensorRemainder(u, v), ParityTol.Ulp(8, 1e-6), a, bnz);

        yield return new OpCase("TensorLerp[4,64]", "arithmetic", e => e.TensorLerp(a.F(), b.F(), 0.3f), e => e.TensorLerp(a.D(), b.D(), 0.3), ParityTol.Exact, opMethod: "TensorLerp");
        yield return new OpCase("TensorClip[4,64]", "arithmetic", e => e.TensorClip(a.F(), -0.5f, 0.5f), e => e.TensorClip(a.D(), -0.5, 0.5), ParityTol.Exact, opMethod: "TensorClip");
        yield return new OpCase("TensorThreshold[4,64]", "arithmetic", e => e.TensorThreshold(a.F(), 0.0f, 0.0f), e => e.TensorThreshold(a.D(), 0.0, 0.0), ParityTol.Exact, opMethod: "TensorThreshold");
        // A nonzero fill value: WebGPU's threshold kernel once ignored it and always wrote 0.
        yield return new OpCase("TensorThreshold[4,64;v0.25]", "arithmetic", e => e.TensorThreshold(a.F(), 0.1f, 0.25f), e => e.TensorThreshold(a.D(), 0.1, 0.25), ParityTol.Exact, opMethod: "TensorThreshold");
        yield return new OpCase("TensorSoftShrink[4,64;l0.3]", "arithmetic", e => e.TensorSoftShrink(a.F(), 0.3f), e => e.TensorSoftShrink(a.D(), 0.3), ParityTol.Exact, opMethod: "TensorSoftShrink");

        yield return U("TensorErfinv", "arithmetic", (e, t) => e.TensorErfinv(t), (e, t) => e.TensorErfinv(t), ParityTol.Ulp(256, 1e-5), OpInput.Rand(805, s, -0.9, 0.9));
        yield return U("TensorI0", "arithmetic", (e, t) => e.TensorI0(t), (e, t) => e.TensorI0(t), ParityTol.Ulp(256, 1e-5), OpInput.Rand(806, s, -2.0, 2.0));

        // Shape / movement — bit-exact.
        var m = OpInput.Rand(810, new[] { 4, 8 });
        var sq = OpInput.Rand(811, new[] { 4, 1, 8 });
        var diag = OpInput.Rand(812, new[] { 4 });
        yield return new OpCase("TensorSqueeze[4,1,8;ax1]", "shape", e => e.TensorSqueeze(sq.F(), 1), e => e.TensorSqueeze(sq.D(), 1), ParityTol.Exact, opMethod: "TensorSqueeze") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        yield return new OpCase("TensorNarrow[4,8;d1,1,4]", "shape", e => e.TensorNarrow(m.F(), 1, 1, 4), e => e.TensorNarrow(m.D(), 1, 1, 4), ParityTol.Exact, opMethod: "TensorNarrow") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        yield return new OpCase("TensorRepeatInterleave[4,8;2,d0]", "shape", e => e.TensorRepeatInterleave(m.F(), 2, 0), e => e.TensorRepeatInterleave(m.D(), 2, 0), ParityTol.Exact, opMethod: "TensorRepeatInterleave");
        yield return new OpCase("TensorTile[4,8;2,1]", "shape", e => e.TensorTile(m.F(), new[] { 2, 1 }), e => e.TensorTile(m.D(), new[] { 2, 1 }), ParityTol.Exact, opMethod: "TensorTile");
        yield return new OpCase("TensorRot90[4,8]", "shape", e => e.TensorRot90(m.F(), 1, new[] { 0, 1 }), e => e.TensorRot90(m.D(), 1, new[] { 0, 1 }), ParityTol.Exact, opMethod: "TensorRot90");
        yield return new OpCase("TensorDiag[4]", "shape", e => e.TensorDiag(diag.F()), e => e.TensorDiag(diag.D()), ParityTol.Exact, opMethod: "TensorDiag");
        yield return new OpCase("TensorFliplr[4,8]", "shape", e => e.TensorFliplr(m.F()), e => e.TensorFliplr(m.D()), ParityTol.Exact, opMethod: "TensorFliplr");
        yield return new OpCase("TensorFlipud[4,8]", "shape", e => e.TensorFlipud(m.F()), e => e.TensorFlipud(m.D()), ParityTol.Exact, opMethod: "TensorFlipud");
        yield return new OpCase("TensorRepeatElements[4,8;2,ax0]", "shape", e => e.TensorRepeatElements(m.F(), 2, 0), e => e.TensorRepeatElements(m.D(), 2, 0), ParityTol.Exact, opMethod: "TensorRepeatElements")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };

        // Cumulative selection.
        var rr = OpInput.Rand(820, new[] { 4, 32 });
        yield return new OpCase("TensorCumMax[4,32;ax1]", "reduction", e => e.TensorCumMax(rr.F(), 1), e => e.TensorCumMax(rr.D(), 1), ParityTol.Exact, opMethod: "TensorCumMax");
    }

    // Conv variants, index/embedding ops, losses (incl. the #775 BCE-with-logits), concat/stack.
    public static IEnumerable<OpCase> ConvIndexLoss()
    {
        // Conv variants.
        yield return new OpCase("Conv1D[1,3,16;k8,3,3]", "conv",
            e => e.Conv1D(OpInput.Rand(700, new[] { 1, 3, 16 }).F(), OpInput.Rand(701, new[] { 8, 3, 3 }).F(), 1, 0, 1),
            e => e.Conv1D(OpInput.Rand(700, new[] { 1, 3, 16 }).D(), OpInput.Rand(701, new[] { 8, 3, 3 }).D(), 1, 0, 1), ParityTol.Accum(1e-3), opMethod: "Conv1D");
        yield return new OpCase("Conv3D[1,2,4,4,4;k3,2,2,2,2]", "conv",
            e => e.Conv3D(OpInput.Rand(702, new[] { 1, 2, 4, 4, 4 }).F(), OpInput.Rand(703, new[] { 3, 2, 2, 2, 2 }).F(), 1, 0, 1),
            e => e.Conv3D(OpInput.Rand(702, new[] { 1, 2, 4, 4, 4 }).D(), OpInput.Rand(703, new[] { 3, 2, 2, 2, 2 }).D(), 1, 0, 1), ParityTol.Accum(1e-3), opMethod: "Conv3D");
        yield return new OpCase("DepthwiseConv2D[1,4,8,8;k4,1,3,3]", "conv",
            e => e.DepthwiseConv2D(OpInput.Rand(704, new[] { 1, 4, 8, 8 }).F(), OpInput.Rand(705, new[] { 4, 1, 3, 3 }).F(), new[] { 1, 1 }, new[] { 1, 1 }),
            e => e.DepthwiseConv2D(OpInput.Rand(704, new[] { 1, 4, 8, 8 }).D(), OpInput.Rand(705, new[] { 4, 1, 3, 3 }).D(), new[] { 1, 1 }, new[] { 1, 1 }), ParityTol.Accum(1e-3), opMethod: "DepthwiseConv2D");

        // Index / embedding (Tensor<int> indices are identical across float/double runs).
        yield return new OpCase("Embedding[idx4;table10,8]", "index",
            e => e.Embedding(new Tensor<int>(new[] { 1, 3, 0, 5 }, new[] { 4 }), OpInput.Rand(710, new[] { 10, 8 }).F()),
            e => e.Embedding(new Tensor<int>(new[] { 1, 3, 0, 5 }, new[] { 4 }), OpInput.Rand(710, new[] { 10, 8 }).D()), ParityTol.Exact, opMethod: "Embedding",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput);
        yield return new OpCase("TensorIndexSelect[6,8;ax0]", "index",
            e => e.TensorIndexSelect(OpInput.Rand(711, new[] { 6, 8 }).F(), new Tensor<int>(new[] { 0, 2, 5, 1 }, new[] { 4 }), 0),
            e => e.TensorIndexSelect(OpInput.Rand(711, new[] { 6, 8 }).D(), new Tensor<int>(new[] { 0, 2, 5, 1 }, new[] { 4 }), 0), ParityTol.Exact, opMethod: "TensorIndexSelect",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput)
        { GraphCaptureRecordsMixedSignature = true };

        // Losses (reductions → relative tol). BCEWithLogits is the #775 loss itself.
        var pred = OpInput.Rand(720, new[] { 4, 64 });
        var tgt01 = OpInput.Rand(721, new[] { 4, 64 }, 0.0, 1.0);
        yield return new OpCase("TensorMSELoss[4,64]", "loss", e => e.TensorMSELoss(pred.F(), tgt01.F()), e => e.TensorMSELoss(pred.D(), tgt01.D()), ParityTol.Accum(1e-3), opMethod: "TensorMSELoss");
        yield return new OpCase("TensorL1Loss[4,64]", "loss", e => e.TensorL1Loss(pred.F(), tgt01.F()), e => e.TensorL1Loss(pred.D(), tgt01.D()), ParityTol.Accum(1e-3), opMethod: "TensorL1Loss");
        yield return new OpCase("TensorHuberLoss[4,64]", "loss", e => e.TensorHuberLoss(pred.F(), tgt01.F(), 1.0), e => e.TensorHuberLoss(pred.D(), tgt01.D(), 1.0), ParityTol.Accum(1e-3), opMethod: "TensorHuberLoss");
        yield return new OpCase("TensorBCEWithLogitsLoss[4,64]", "loss", e => e.TensorBCEWithLogitsLoss(pred.F(), tgt01.F()), e => e.TensorBCEWithLogitsLoss(pred.D(), tgt01.D()), ParityTol.Accum(1e-3), opMethod: "TensorBCEWithLogitsLoss");

        var kdStudent = OpInput.Rand(722, new[] { 4, 16 }, -2.5, 2.5);
        var kdTeacher = OpInput.Rand(723, new[] { 4, 16 }, -2.5, 2.5);
        var kdDenseTargets = OpInput.From(
            Enumerable.Range(0, 4 * 16).Select(idx => ((idx % 16) == ((idx / 16) * 3 % 16)) ? 0.7 : 0.3 / 15.0).ToArray(),
            new[] { 4, 16 });
        Tensor<int> KdTargetIndices() => new(new[] { 2, -1, 7, 13 }, new[] { 4 });
        yield return new OpCase("TensorDistillationKlCrossEntropy[4,16;dense]", "loss",
            e => e.TensorDistillationKlCrossEntropy(kdStudent.F(), kdTeacher.F(), kdDenseTargets.F(), null, 2.0, 0.35),
            e => e.TensorDistillationKlCrossEntropy(kdStudent.D(), kdTeacher.D(), kdDenseTargets.D(), null, 2.0, 0.35),
            ParityTol.Accum(1e-4), opMethod: "TensorDistillationKlCrossEntropy",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorDistillationKlCrossEntropy_Tensor_T_Tensor_T_Tensor_T_Tensor_Int32_Double_Double)
        { GraphCaptureRecordsMixedSignature = true };
        yield return new OpCase("TensorDistillationKlCrossEntropy[4,16;index]", "loss",
            e => e.TensorDistillationKlCrossEntropy(kdStudent.F(), kdTeacher.F(), null, KdTargetIndices(), 2.0, 0.35),
            e => e.TensorDistillationKlCrossEntropy(kdStudent.D(), kdTeacher.D(), null, KdTargetIndices(), 2.0, 0.35),
            ParityTol.Accum(1e-4), opMethod: "TensorDistillationKlCrossEntropy",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorDistillationKlCrossEntropy_Tensor_T_Tensor_T_Tensor_T_Tensor_Int32_Double_Double)
        { GraphCaptureRecordsMixedSignature = true };

        var kdTopProbs = OpInput.From(new[]
        {
            0.35, 0.20, 0.12, 0.08,
            0.40, 0.18, 0.10, 0.07,
            0.30, 0.22, 0.15, 0.05,
            0.45, 0.15, 0.09, 0.06,
        }, new[] { 4, 4 });
        Tensor<int> KdTopIndices() => new(new[]
        {
            1, 5, 9, 14,
            0, 3, 8, 12,
            2, 6, 10, 15,
            4, 7, 11, 13,
        }, new[] { 4, 4 });
        yield return new OpCase("TensorSparseTopKTailDistillationLoss[4,16;k4;dense]", "loss",
            e => e.TensorSparseTopKTailDistillationLoss(kdStudent.F(), kdTopProbs.F(), KdTopIndices(), kdDenseTargets.F(), null, 2.0, 0.35),
            e => e.TensorSparseTopKTailDistillationLoss(kdStudent.D(), kdTopProbs.D(), KdTopIndices(), kdDenseTargets.D(), null, 2.0, 0.35),
            ParityTol.Accum(1e-4), opMethod: "TensorSparseTopKTailDistillationLoss",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorSparseTopKTailDistillationLoss_Tensor_T_Tensor_T_Tensor_Int32_Tensor_T_Tensor_Int32_Double_Double)
        { GraphCaptureRecordsMixedSignature = true };
        yield return new OpCase("TensorSparseTopKTailDistillationLoss[4,16;k4;index]", "loss",
            e => e.TensorSparseTopKTailDistillationLoss(kdStudent.F(), kdTopProbs.F(), KdTopIndices(), null, KdTargetIndices(), 2.0, 0.35),
            e => e.TensorSparseTopKTailDistillationLoss(kdStudent.D(), kdTopProbs.D(), KdTopIndices(), null, KdTargetIndices(), 2.0, 0.35),
            ParityTol.Accum(1e-4), opMethod: "TensorSparseTopKTailDistillationLoss",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorSparseTopKTailDistillationLoss_Tensor_T_Tensor_T_Tensor_Int32_Tensor_T_Tensor_Int32_Double_Double)
        { GraphCaptureRecordsMixedSignature = true };

        // The loss-component overloads return the same loss and also add [DistillationLossComponents.Count] sums to
        // their accumulator (KnowledgeDistillationFusedKernelTests.Components checks the sums themselves).
        yield return new OpCase("TensorDistillationKlCrossEntropy[4,16;index;components]", "loss",
            e => e.TensorDistillationKlCrossEntropy(kdStudent.F(), kdTeacher.F(), null, KdTargetIndices(), 2.0, 0.35,
                new Tensor<float>(new[] { DistillationLossComponents.Count })),
            e => e.TensorDistillationKlCrossEntropy(kdStudent.D(), kdTeacher.D(), null, KdTargetIndices(), 2.0, 0.35,
                new Tensor<double>(new[] { DistillationLossComponents.Count })),
            ParityTol.Accum(1e-4), opMethod: "TensorDistillationKlCrossEntropy",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorDistillationKlCrossEntropy_Tensor_T_Tensor_T_Tensor_T_Tensor_Int32_Double_Double_Tensor_T)
        { GraphCaptureRecordsMixedSignature = true };
        yield return new OpCase("TensorSparseTopKTailDistillationLoss[4,16;k4;dense;components]", "loss",
            e => e.TensorSparseTopKTailDistillationLoss(kdStudent.F(), kdTopProbs.F(), KdTopIndices(), kdDenseTargets.F(), null, 2.0, 0.35,
                new Tensor<float>(new[] { DistillationLossComponents.Count })),
            e => e.TensorSparseTopKTailDistillationLoss(kdStudent.D(), kdTopProbs.D(), KdTopIndices(), kdDenseTargets.D(), null, 2.0, 0.35,
                new Tensor<double>(new[] { DistillationLossComponents.Count })),
            ParityTol.Accum(1e-4), opMethod: "TensorSparseTopKTailDistillationLoss",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorSparseTopKTailDistillationLoss_Tensor_T_Tensor_T_Tensor_Int32_Tensor_T_Tensor_Int32_Double_Double_Tensor_T)
        { GraphCaptureRecordsMixedSignature = true };

        // Fused linear readout + sparse top-K tail distillation loss: [4,8]x[8,16] + bias, the same top-4 targets.
        var kdHidden = OpInput.Rand(4930, new[] { 4, 8 });
        var kdReadout = OpInput.Rand(4931, new[] { 8, 16 });
        var kdReadoutBias = OpInput.Rand(4932, new[] { 16 });
        yield return new OpCase("FusedLinearSparseTopKTailDistillationLoss[4,8;v16;k4;index]", "loss",
            e => e.FusedLinearSparseTopKTailDistillationLoss(kdHidden.F(), kdReadout.F(), kdReadoutBias.F(), kdTopProbs.F(), KdTopIndices(), KdTargetIndices(), 2.0, 0.35),
            e => e.FusedLinearSparseTopKTailDistillationLoss(kdHidden.D(), kdReadout.D(), kdReadoutBias.D(), kdTopProbs.D(), KdTopIndices(), KdTargetIndices(), 2.0, 0.35),
            ParityTol.Accum(1e-4), opMethod: "FusedLinearSparseTopKTailDistillationLoss",
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput)
        { GraphCaptureRecordsMixedSignature = true };

        // Concat / stack — pure movement, bit-exact.
        var c1 = OpInput.Rand(730, new[] { 4, 8 }); var c2 = OpInput.Rand(731, new[] { 4, 8 });
        yield return new OpCase("TensorConcatenate[2x4,8;ax0]", "shape",
            e => e.TensorConcatenate(new[] { c1.F(), c2.F() }, 0), e => e.TensorConcatenate(new[] { c1.D(), c2.D() }, 0), ParityTol.Exact, opMethod: "TensorConcatenate");
        yield return new OpCase("TensorStack[2x4,8;ax0]", "shape",
            e => e.TensorStack(new[] { c1.F(), c2.F() }, 0), e => e.TensorStack(new[] { c1.D(), c2.D() }, 0), ParityTol.Exact, opMethod: "TensorStack");
        yield return new OpCase("Concat[2x4,8;ax1]", "shape",
            e => e.Concat(new[] { c1.F(), c2.F() }, 1), e => e.Concat(new[] { c1.D(), c2.D() }, 1), ParityTol.Exact, opMethod: "Concat");
    }

    // Activation backward/derivative ops and the matmul/linear family.
    public static IEnumerable<OpCase> BackwardMatmul()
    {
        var s = new[] { 4, 64 };
        var go = OpInput.Rand(600, s);
        var inp = OpInput.Rand(601, s, -4.0, 4.0);

        // FOUND (quarantined): GPU MishBackward is NONDETERMINISTIC run-to-run (racy/uninitialized
        // kernel, like the frac bug) — a real GPU bug the determinism check catches intermittently.
        yield return new OpCase("MishBackward[4,64]", "activation-bwd", e => e.MishBackward(go.F(), inp.F()), e => e.MishBackward(go.D(), inp.D()), ParityTol.Ulp(64, 1e-6), opMethod: "MishBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("SwishBackward[4,64]", "activation-bwd", e => e.SwishBackward(go.F(), inp.F()), e => e.SwishBackward(go.D(), inp.D()), ParityTol.Ulp(64, 1e-6), opMethod: "SwishBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("SoftplusBackward[4,64]", "activation-bwd", e => e.SoftplusBackward(go.F(), inp.F()), e => e.SoftplusBackward(go.D(), inp.D()), ParityTol.Ulp(64, 1e-6), opMethod: "SoftplusBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("SeluBackward[4,64]", "activation-bwd", e => e.SeluBackward(go.F(), inp.F()), e => e.SeluBackward(go.D(), inp.D()), ParityTol.Ulp(64, 1e-6), opMethod: "SeluBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("HardswishBackward[4,64]", "activation-bwd", e => e.HardswishBackward(go.F(), inp.F()), e => e.HardswishBackward(go.D(), inp.D()), ParityTol.Ulp(16, 1e-6), opMethod: "HardswishBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("HardsigmoidBackward[4,64]", "activation-bwd", e => e.HardsigmoidBackward(go.F(), inp.F()), e => e.HardsigmoidBackward(go.D(), inp.D()), ParityTol.Exact, opMethod: "HardsigmoidBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        // #775: CPU GeluBackward now evaluates its derivative via the accurate Padé sigmoid (same
        // fix family as the forward), so it matches the GPU builtin-tanh derivative tightly.
        yield return new OpCase("GeluBackward[4,64]", "activation-bwd", e => e.GeluBackward(go.F(), inp.F()), e => e.GeluBackward(go.D(), inp.D()), ParityTol.Accum(1e-3), opMethod: "GeluBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("Relu6Backward[4,64]", "activation-bwd", e => e.Relu6Backward(go.F(), inp.F()), e => e.Relu6Backward(go.D(), inp.D()), ParityTol.Exact, opMethod: "Relu6Backward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("LeakyReluBackward[4,64]", "activation-bwd", e => e.LeakyReluBackward(go.F(), inp.F(), 0.1), e => e.LeakyReluBackward(go.D(), inp.D(), 0.1), ParityTol.Ulp(4, 1e-6), opMethod: "LeakyReluBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("EluBackward[4,64]", "activation-bwd",
            e => e.EluBackward(go.F(), inp.F(), e.ELU(inp.F(), 1.0), 1.0), e => e.EluBackward(go.D(), inp.D(), e.ELU(inp.D(), 1.0), 1.0), ParityTol.Ulp(64, 1e-6), opMethod: "EluBackward", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        yield return new OpCase("ReLUDerivative[4,64]", "activation-bwd", e => e.ReLUDerivative(inp.F()), e => e.ReLUDerivative(inp.D()), ParityTol.Exact,
            opMethod: "ReLUDerivative", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("SigmoidDerivative[4,64]", "activation-bwd", e => e.SigmoidDerivative(OpInput.Rand(602, s, 0.1, 0.9).F()), e => e.SigmoidDerivative(OpInput.Rand(602, s, 0.1, 0.9).D()), ParityTol.Ulp(8, 1e-6),
            opMethod: "SigmoidDerivative", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        yield return new OpCase("TanhDerivative[4,64]", "activation-bwd", e => e.TanhDerivative(OpInput.Rand(603, s, -0.9, 0.9).F()), e => e.TanhDerivative(OpInput.Rand(603, s, -0.9, 0.9).D()), ParityTol.Ulp(8, 1e-6),
            opMethod: "TanhDerivative", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);

        // Matmul / linear family.
        var ba = OpInput.Rand(610, new[] { 2, 4, 8 });
        var bb = OpInput.Rand(611, new[] { 2, 8, 6 });
        yield return new OpCase("BatchMatMul[2,4,8x2,8,6]", "matmul", e => e.BatchMatMul(ba.F(), bb.F()), e => e.BatchMatMul(ba.D(), bb.D()), ParityTol.Accum(1e-3), opMethod: "BatchMatMul");
        yield return new OpCase("TensorBatchMatMul[2,4,8x2,8,6]", "matmul", e => e.TensorBatchMatMul(ba.F(), bb.F()), e => e.TensorBatchMatMul(ba.D(), bb.D()), ParityTol.Accum(1e-3), opMethod: "TensorBatchMatMul");
        var ta = OpInput.Rand(612, new[] { 4, 8 });
        var tbt = OpInput.Rand(613, new[] { 6, 8 });
        yield return new OpCase("TensorMatMulTransposed[4,8x6,8]", "matmul", e => e.TensorMatMulTransposed(ta.F(), tbt.F()), e => e.TensorMatMulTransposed(ta.D(), tbt.D()), ParityTol.Accum(1e-3), opMethod: "TensorMatMulTransposed");
        var mmIn = OpInput.Rand(614, new[] { 4, 6 });
        var mmA = OpInput.Rand(615, new[] { 4, 8 });
        var mmB = OpInput.Rand(616, new[] { 8, 6 });
        yield return new OpCase("TensorAddMM[4,6;4,8x8,6]", "matmul", e => e.TensorAddMM(mmIn.F(), mmA.F(), mmB.F()), e => e.TensorAddMM(mmIn.D(), mmA.D(), mmB.D()), ParityTol.Accum(1e-3), opMethod: "TensorAddMM");
        yield return new OpCase("TensorDot[4,8.8,6]", "matmul", e => e.TensorDot(mmA.F(), mmB.F(), new[] { 1 }, new[] { 0 }), e => e.TensorDot(mmA.D(), mmB.D(), new[] { 1 }, new[] { 0 }), ParityTol.Accum(1e-3), opMethod: "TensorDot");
        yield return new OpCase("TensorOuter[4x6]", "matmul", e => e.TensorOuter(OpInput.Rand(617, new[] { 4 }).F(), OpInput.Rand(618, new[] { 6 }).F()), e => e.TensorOuter(OpInput.Rand(617, new[] { 4 }).D(), OpInput.Rand(618, new[] { 6 }).D()), ParityTol.Ulp(2, 1e-6), opMethod: "TensorOuter")
        { GraphCaptureExpectation = GraphCaptureExpectation.Required };
        yield return new OpCase("TensorKron[2,3x2,2]", "matmul", e => e.TensorKron(OpInput.Rand(619, new[] { 2, 3 }).F(), OpInput.Rand(620, new[] { 2, 2 }).F()), e => e.TensorKron(OpInput.Rand(619, new[] { 2, 3 }).D(), OpInput.Rand(620, new[] { 2, 2 }).D()), ParityTol.Ulp(2, 1e-6), opMethod: "TensorKron");

        // Variadic reductions over a small tensor list.
        var m1 = OpInput.Rand(630, s); var m2 = OpInput.Rand(631, s); var m3 = OpInput.Rand(632, s);
        yield return new OpCase("TensorAddMany[3x4,64]", "arithmetic", e => e.TensorAddMany(m1.F(), m2.F(), m3.F()), e => e.TensorAddMany(m1.D(), m2.D(), m3.D()), ParityTol.Ulp(4, 1e-6), opMethod: "TensorAddMany");
        var n1 = OpInput.Rand(633, s, 0.8, 1.2); var n2 = OpInput.Rand(634, s, 0.8, 1.2); var n3 = OpInput.Rand(635, s, 0.8, 1.2);
        yield return new OpCase("TensorMultiplyMany[3x4,64]", "arithmetic", e => e.TensorMultiplyMany(n1.F(), n2.F(), n3.F()), e => e.TensorMultiplyMany(n1.D(), n2.D(), n3.D()), ParityTol.Ulp(8, 1e-6), opMethod: "TensorMultiplyMany");
    }

    // Reductions / cumulative, comparison, norm family, and pooling.
    public static IEnumerable<OpCase> ReduceNormPool()
    {
        // Reductions & cumulative.
        var r = OpInput.Rand(500, new[] { 4, 32 });
        yield return new OpCase("TensorCumSum[4,32;ax1]", "reduction", e => e.TensorCumSum(r.F(), 1), e => e.TensorCumSum(r.D(), 1), ParityTol.Accum(1e-3), opMethod: "TensorCumSum");
        yield return new OpCase("TensorCumProd[4,32;ax1]", "reduction", e => e.TensorCumProd(OpInput.Rand(501, new[] { 4, 32 }, 0.8, 1.2).F(), 1), e => e.TensorCumProd(OpInput.Rand(501, new[] { 4, 32 }, 0.8, 1.2).D(), 1), ParityTol.Accum(1e-3), opMethod: "TensorCumProd");
        yield return new OpCase("TensorNorm[4,32;ax1]", "reduction", e => e.TensorNorm(r.F(), 1, false), e => e.TensorNorm(r.D(), 1, false), ParityTol.Accum(1e-3), opMethod: "TensorNorm");
        yield return new OpCase("TensorStd[4,32]", "reduction", e => e.TensorStd(r.F()), e => e.TensorStd(r.D()), ParityTol.Accum(1e-3), opMethod: "TensorStd");
        yield return new OpCase("TensorVar[4,32]", "reduction", e => e.TensorVar(r.F()), e => e.TensorVar(r.D()), ParityTol.Accum(1e-3), opMethod: "TensorVar");
        yield return new OpCase("ReduceStd[4,32;ax1]", "reduction", e => e.ReduceStd(r.F(), new[] { 1 }, false), e => e.ReduceStd(r.D(), new[] { 1 }, false), ParityTol.Accum(1e-3), opMethod: "ReduceStd");
        yield return new OpCase("ReduceVariance[4,32;ax1]", "reduction", e => e.ReduceVariance(r.F(), new[] { 1 }, false), e => e.ReduceVariance(r.D(), new[] { 1 }, false), ParityTol.Accum(1e-3), opMethod: "ReduceVariance");
        yield return new OpCase("TensorLogSumExp[4,32;ax1]", "reduction", e => e.TensorLogSumExp(r.F(), 1, false), e => e.TensorLogSumExp(r.D(), 1, false), ParityTol.Accum(1e-3), opMethod: "TensorLogSumExp");

        // Comparison / selection — 0/1 or exact-select, bit-exact.
        var a = OpInput.Rand(510, new[] { 4, 64 });
        var b = OpInput.Rand(511, new[] { 4, 64 });
        yield return B("TensorGreaterThan", "comparison", (e, u, v) => e.TensorGreaterThan(u, v), (e, u, v) => e.TensorGreaterThan(u, v), ParityTol.Exact, a, b);
        yield return B("TensorLessThan", "comparison", (e, u, v) => e.TensorLessThan(u, v), (e, u, v) => e.TensorLessThan(u, v), ParityTol.Exact, a, b);
        yield return new OpCase("TensorNotEquals[4,64]", "comparison", e => e.TensorNotEquals(a.F(), 0.5f), e => e.TensorNotEquals(a.D(), 0.5), ParityTol.Exact, opMethod: "TensorNotEquals");
        {
            // Where(cond, x, y): cond is a 0/1 tensor.
            var condData = new double[256];
            var rng = new Random(512);
            for (int i = 0; i < condData.Length; i++) condData[i] = rng.NextDouble() < 0.5 ? 0.0 : 1.0;
            var cond = OpInput.FixedFrom(condData, new[] { 4, 64 });
            yield return new OpCase("TensorWhere[4,64]", "comparison",
                e => e.TensorWhere(cond.F(), a.F(), b.F()), e => e.TensorWhere(cond.D(), a.D(), b.D()), ParityTol.Exact, opMethod: "TensorWhere");

            bool[] boolCondition = condData.Select(value => value != 0.0).ToArray();
            Bit[] bitCondition = boolCondition.Select(value => value ? Bit.True : Bit.False).ToArray();
            yield return new OpCase("TensorWhere[4,64;bool]", "comparison",
                e => e.TensorWhere(new Tensor<bool>((bool[])boolCondition.Clone(), new[] { 4, 64 }), a.F(), b.F()),
                e => e.TensorWhere(new Tensor<bool>((bool[])boolCondition.Clone(), new[] { 4, 64 }), a.D(), b.D()),
                ParityTol.Exact, opMethod: "TensorWhere",
                graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
                graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorWhere_Tensor_Boolean_Tensor_T_Tensor_T);
            yield return new OpCase("TensorWhere[4,64;bit]", "comparison",
                e => e.TensorWhere(new Tensor<Bit>((Bit[])bitCondition.Clone(), new[] { 4, 64 }), a.F(), b.F()),
                e => e.TensorWhere(new Tensor<Bit>((Bit[])bitCondition.Clone(), new[] { 4, 64 }), a.D(), b.D()),
                ParityTol.Exact, opMethod: "TensorWhere",
                graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput,
                graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorWhere_Tensor_Bit_Tensor_T_Tensor_T);
        }

        // Norm family.
        var nx = OpInput.Rand(520, new[] { 4, 64 });
        var g = OpInput.Rand(521, new[] { 64 }, 0.5, 1.5);
        var be = OpInput.Rand(522, new[] { 64 }, -0.2, 0.2);
        yield return new OpCase("TensorLayerNorm[4,64]", "norm", e => e.TensorLayerNorm(nx.F(), g.F(), be.F(), 1e-5), e => e.TensorLayerNorm(nx.D(), g.D(), be.D(), 1e-5), ParityTol.Accum(1e-3), opMethod: "TensorLayerNorm");
        yield return new OpCase("RMSNorm[4,64]", "norm", e => { var y = e.RMSNorm(nx.F(), g.F(), 1e-5, out _); return y; }, e => { var y = e.RMSNorm(nx.D(), g.D(), 1e-5, out _); return y; }, ParityTol.Accum(1e-3), opMethod: "RMSNorm");
        {
            var gx = OpInput.Rand(523, new[] { 2, 8, 4, 4 });
            var gg = OpInput.Rand(524, new[] { 8 }, 0.5, 1.5);
            var gb = OpInput.Rand(525, new[] { 8 }, -0.2, 0.2);
            yield return new OpCase("GroupNorm[2,8,4,4;g2]", "norm", e => { var y = e.GroupNorm(gx.F(), 2, gg.F(), gb.F(), 1e-5, out _, out _); return y; }, e => { var y = e.GroupNorm(gx.D(), 2, gg.D(), gb.D(), 1e-5, out _, out _); return y; }, ParityTol.Accum(1e-3), opMethod: "GroupNorm");
            yield return new OpCase("InstanceNorm[2,8,4,4]", "norm", e => { var y = e.InstanceNorm(gx.F(), gg.F(), gb.F(), 1e-5, out _, out _); return y; }, e => { var y = e.InstanceNorm(gx.D(), gg.D(), gb.D(), 1e-5, out _, out _); return y; }, ParityTol.Accum(1e-3), opMethod: "InstanceNorm");
        }

        // Pooling (NCHW).
        var p = OpInput.Rand(530, new[] { 1, 4, 8, 8 });
        yield return new OpCase("MaxPool2D[1,4,8,8;k2]", "pool", e => e.MaxPool2D(p.F(), 2), e => e.MaxPool2D(p.D(), 2), ParityTol.Exact, opMethod: "MaxPool2D");
        yield return new OpCase("AvgPool2D[1,4,8,8;k2]", "pool", e => e.AvgPool2D(p.F(), 2), e => e.AvgPool2D(p.D(), 2), ParityTol.Accum(1e-3), opMethod: "AvgPool2D");
        yield return new OpCase("GlobalAvgPool2D[1,4,8,8]", "pool", e => e.GlobalAvgPool2D(p.F()), e => e.GlobalAvgPool2D(p.D()), ParityTol.Accum(1e-3), opMethod: "GlobalAvgPool2D");
        yield return new OpCase("GlobalMaxPool2D[1,4,8,8]", "pool", e => e.GlobalMaxPool2D(p.F()), e => e.GlobalMaxPool2D(p.D()), ParityTol.Exact, opMethod: "GlobalMaxPool2D");
    }

    // Binary elementwise, scalar-arg, and shape ops (the last are pure movement → bit-exact).
    public static IEnumerable<OpCase> BinaryScalarShape()
    {
        var s = new[] { 4, 64 };
        var a = OpInput.Rand(400, s);
        var b = OpInput.Rand(401, s);
        var bpos = OpInput.Rand(402, s, 0.5, 3.0);
        var brow = OpInput.Rand(403, new[] { 1, 64 });
        var bcol = OpInput.Rand(405, new[] { 64, 1 });
        var square = OpInput.Rand(406, new[] { 64, 64 });

        // Binary (two same-shape tensors).
        yield return B("TensorMax", "arithmetic", (e, u, v) => e.TensorMax(u, v), (e, u, v) => e.TensorMax(u, v), ParityTol.Exact, a, b);
        yield return B("TensorMin", "arithmetic", (e, u, v) => e.TensorMin(u, v), (e, u, v) => e.TensorMin(u, v), ParityTol.Exact, a, b);
        yield return B("TensorHypot", "arithmetic", (e, u, v) => e.TensorHypot(u, v), (e, u, v) => e.TensorHypot(u, v), ParityTol.Ulp(16, 1e-6), a, b);
        yield return B("TensorCopysign", "arithmetic", (e, u, v) => e.TensorCopysign(u, v), (e, u, v) => e.TensorCopysign(u, v), ParityTol.Exact, a, b);
        yield return B("TensorLogAddExp", "arithmetic", (e, u, v) => e.TensorLogAddExp(u, v), (e, u, v) => e.TensorLogAddExp(u, v), ParityTol.Ulp(64, 1e-6), a, b);

        // Broadcast binary. These used to name TensorBroadcastAdd and friends; those are gone from
        // IEngine and the plain ops broadcast implicitly, so the cases now drive TensorAdd et al.
        // They need Bb rather than B: the display id is built from the FIRST operand's shape alone,
        // so "TensorAdd[4,64]" here would collide with the equal-shape case above and the registry
        // dictionary would throw on the duplicate key, failing every parity test at once.
        yield return Bb("TensorAdd", "bcast-row", "arithmetic", (e, u, v) => e.TensorAdd(u, v), (e, u, v) => e.TensorAdd(u, v), ParityTol.Exact, a, brow);
        yield return Bb("TensorSubtract", "bcast-row", "arithmetic", (e, u, v) => e.TensorSubtract(u, v), (e, u, v) => e.TensorSubtract(u, v), ParityTol.Exact, a, brow);
        yield return Bb("TensorMultiply", "bcast-row", "arithmetic", (e, u, v) => e.TensorMultiply(u, v), (e, u, v) => e.TensorMultiply(u, v), ParityTol.Ulp(2, 1e-6), a, brow);
        yield return Bb("TensorDivide", "bcast-row", "arithmetic", (e, u, v) => e.TensorDivide(u, v), (e, u, v) => e.TensorDivide(u, v), ParityTol.Ulp(4, 1e-6), a, OpInput.Rand(404, new[] { 1, 64 }, 0.5, 3.0));
        yield return Bb("TensorAdd", "bcast-col", "arithmetic", (e, u, v) => e.TensorAdd(u, v), (e, u, v) => e.TensorAdd(u, v), ParityTol.Exact, square, bcol);
        yield return Bb("TensorSubtract", "bcast-col", "arithmetic", (e, u, v) => e.TensorSubtract(u, v), (e, u, v) => e.TensorSubtract(u, v), ParityTol.Exact, square, bcol);
        yield return Bb("TensorMultiply", "bcast-col", "arithmetic", (e, u, v) => e.TensorMultiply(u, v), (e, u, v) => e.TensorMultiply(u, v), ParityTol.Ulp(2, 1e-6), square, bcol);
        yield return Bb("TensorDivide", "bcast-col", "arithmetic", (e, u, v) => e.TensorDivide(u, v), (e, u, v) => e.TensorDivide(u, v), ParityTol.Ulp(4, 1e-6), square, OpInput.Rand(407, new[] { 64, 1 }, 0.5, 3.0));

        // Scalar-arg ops.
        yield return new OpCase("TensorAddScalar[4,64]", "arithmetic", e => e.TensorAddScalar(a.F(), 1.5f), e => e.TensorAddScalar(a.D(), 1.5), ParityTol.Exact, opMethod: "TensorAddScalar");
        yield return new OpCase("TensorSubtractScalar[4,64]", "arithmetic", e => e.TensorSubtractScalar(a.F(), 1.5f), e => e.TensorSubtractScalar(a.D(), 1.5), ParityTol.Exact, opMethod: "TensorSubtractScalar");
        yield return new OpCase("TensorMultiplyScalar[4,64]", "arithmetic", e => e.TensorMultiplyScalar(a.F(), 1.5f), e => e.TensorMultiplyScalar(a.D(), 1.5), ParityTol.Ulp(2, 1e-6), opMethod: "TensorMultiplyScalar");
        yield return new OpCase("TensorDivideScalar[4,64]", "arithmetic", e => e.TensorDivideScalar(a.F(), 1.5f), e => e.TensorDivideScalar(a.D(), 1.5), ParityTol.Ulp(4, 1e-6), opMethod: "TensorDivideScalar");
        yield return new OpCase("TensorClampMin[4,64]", "arithmetic", e => e.TensorClampMin(a.F(), -0.5f), e => e.TensorClampMin(a.D(), -0.5), ParityTol.Exact, opMethod: "TensorClampMin");
        yield return new OpCase("TensorClampMax[4,64]", "arithmetic", e => e.TensorClampMax(a.F(), 0.5f), e => e.TensorClampMax(a.D(), 0.5), ParityTol.Exact, opMethod: "TensorClampMax");
        yield return new OpCase("TensorClamp[4,64]", "arithmetic", e => e.TensorClamp(a.F(), -0.5f, 0.5f), e => e.TensorClamp(a.D(), -0.5, 0.5), ParityTol.Exact, opMethod: "TensorClamp");
        yield return new OpCase("TensorPow[4,64]", "arithmetic", e => e.TensorPow(bpos.F(), 2.0f), e => e.TensorPow(bpos.D(), 2.0), ParityTol.Ulp(64, 1e-6), opMethod: "TensorPow");

        // Shape / movement ops — bit-exact (no arithmetic).
        var m = OpInput.Rand(410, new[] { 4, 8 });
        yield return new OpCase("TensorFlatten[4,8]", "shape", e => e.TensorFlatten(m.F()), e => e.TensorFlatten(m.D()), ParityTol.Exact, opMethod: "TensorFlatten") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        yield return new OpCase("TensorTranspose[4,8]", "shape", e => e.TensorTranspose(m.F()), e => e.TensorTranspose(m.D()), ParityTol.Exact, opMethod: "TensorTranspose");
        yield return new OpCase("TensorFlip[4,8;ax0]", "shape", e => e.TensorFlip(m.F(), new[] { 0 }), e => e.TensorFlip(m.D(), new[] { 0 }), ParityTol.Exact, opMethod: "TensorFlip");
        yield return new OpCase("TensorTril[4,8]", "shape", e => e.TensorTril(m.F(), 0), e => e.TensorTril(m.D(), 0), ParityTol.Exact, opMethod: "TensorTril");
        yield return new OpCase("TensorTriu[4,8]", "shape", e => e.TensorTriu(m.F(), 0), e => e.TensorTriu(m.D(), 0), ParityTol.Exact, opMethod: "TensorTriu");
        yield return new OpCase("TensorRoll[4,8]", "shape", e => e.TensorRoll(m.F(), new[] { 1 }, new[] { 0 }), e => e.TensorRoll(m.D(), new[] { 1 }, new[] { 0 }), ParityTol.Exact, opMethod: "TensorRoll");
        yield return new OpCase("TensorMoveDim[4,8]", "shape", e => e.TensorMoveDim(m.F(), 0, 1), e => e.TensorMoveDim(m.D(), 0, 1), ParityTol.Exact, opMethod: "TensorMoveDim") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        yield return new OpCase("TensorSwapAxes[4,8]", "shape", e => e.TensorSwapAxes(m.F(), 0, 1), e => e.TensorSwapAxes(m.D(), 0, 1), ParityTol.Exact, opMethod: "TensorSwapAxes") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        yield return new OpCase("TensorExpandDims[4,8;ax0]", "shape", e => e.TensorExpandDims(m.F(), 0), e => e.TensorExpandDims(m.D(), 0), ParityTol.Exact, opMethod: "TensorExpandDims") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        yield return new OpCase("TensorBroadcastTo[1,64->4,64]", "shape", e => e.TensorBroadcastTo(brow.F(), new[] { 4, 64 }), e => e.TensorBroadcastTo(brow.D(), new[] { 4, 64 }), ParityTol.Exact, opMethod: "TensorBroadcastTo");
    }

    // ---- batch helpers for the uniform op families -------------------------------------------
    private static string Dims(OpInput i) => string.Join(",", i.Shape);

    /// <summary>Unary elementwise op: Op(tensor).</summary>
    private static OpCase U(
        string method, string cat, System.Func<IEngine, Tensor<float>, Tensor<float>> f,
        System.Func<IEngine, Tensor<double>, Tensor<double>> d, ParityTol tol, OpInput x)
        => new OpCase($"{method}[{Dims(x)}]", cat, e => f(e, x.F()), e => d(e, x.D()), tol, opMethod: method);

    /// <summary>Binary elementwise op: Op(a, b).</summary>
    private static OpCase B(
        string method, string cat, System.Func<IEngine, Tensor<float>, Tensor<float>, Tensor<float>> f,
        System.Func<IEngine, Tensor<double>, Tensor<double>, Tensor<double>> d, ParityTol tol, OpInput a, OpInput b,
        GraphCaptureExpectation graphCaptureExpectation = GraphCaptureExpectation.Required)
        => new OpCase($"{method}[{Dims(a)}]", cat, e => f(e, a.F(), b.F()), e => d(e, a.D(), b.D()), tol,
            opMethod: method, graphCaptureExpectation: graphCaptureExpectation);

    /// <summary>
    /// Binary case with a tag in the display id, for when two cases share an IEngine method and a
    /// first-operand shape. <c>opMethod</c> still carries the bare method so coverage resolves it.
    /// </summary>
    private static OpCase Bb(
        string method, string tag, string cat, System.Func<IEngine, Tensor<float>, Tensor<float>, Tensor<float>> f,
        System.Func<IEngine, Tensor<double>, Tensor<double>, Tensor<double>> d, ParityTol tol, OpInput a, OpInput b)
        => new OpCase($"{method}[{Dims(a)};{tag}]", cat, e => f(e, a.F(), b.F()), e => d(e, a.D(), b.D()), tol, opMethod: method);

    public static IEnumerable<OpCase> Elementwise()
    {
        var s = new[] { 4, 64 };

        // Bounded-range activations (transcendental → a handful of ULP).
        var act = OpInput.Rand(200, s, -6.0, 6.0);
        yield return U("Tanh", "activation", (e, t) => e.Tanh(t), (e, t) => e.Tanh(t), ParityTol.Ulp(16), act);
        yield return U("ReLU", "activation", (e, t) => e.ReLU(t), (e, t) => e.ReLU(t), ParityTol.Exact, act);
        yield return U("Mish", "activation", (e, t) => e.Mish(t), (e, t) => e.Mish(t), ParityTol.Ulp(64, 1e-6), act);
        yield return U("Swish", "activation", (e, t) => e.Swish(t), (e, t) => e.Swish(t), ParityTol.Ulp(64, 1e-6), act);
        yield return U("Softplus", "activation", (e, t) => e.Softplus(t), (e, t) => e.Softplus(t), ParityTol.Ulp(64, 1e-6), act);
        yield return U("HardSwish", "activation", (e, t) => e.HardSwish(t), (e, t) => e.HardSwish(t), ParityTol.Ulp(16, 1e-6), act);
        yield return U("ELU", "activation", (e, t) => e.ELU(t, 1.0), (e, t) => e.ELU(t, 1.0), ParityTol.Ulp(64, 1e-6), act);
        yield return new OpCase($"LeakyReLU[{Dims(act)}]", "activation",
            e => e.LeakyReLU(act.F(), 0.1f), e => e.LeakyReLU(act.D(), 0.1), ParityTol.Ulp(4, 1e-6), opMethod: "LeakyReLU");

        // Elementwise math.
        yield return U("TensorNegate", "arithmetic", (e, t) => e.TensorNegate(t), (e, t) => e.TensorNegate(t), ParityTol.Exact, act);
        yield return U("TensorAbs", "arithmetic", (e, t) => e.TensorAbs(t), (e, t) => e.TensorAbs(t), ParityTol.Exact, act);
        yield return U("TensorSquare", "arithmetic", (e, t) => e.TensorSquare(t), (e, t) => e.TensorSquare(t), ParityTol.Ulp(2, 1e-6), act);
        yield return U("TensorSin", "arithmetic", (e, t) => e.TensorSin(t), (e, t) => e.TensorSin(t), ParityTol.Ulp(64, 1e-6), act);
        yield return U("TensorCos", "arithmetic", (e, t) => e.TensorCos(t), (e, t) => e.TensorCos(t), ParityTol.Ulp(64, 1e-6), act);
        yield return U("TensorExp", "arithmetic", (e, t) => e.TensorExp(t), (e, t) => e.TensorExp(t), ParityTol.Ulp(64, 1e-6),
            OpInput.Rand(201, s, -4.0, 4.0));
        yield return U("TensorLog", "arithmetic", (e, t) => e.TensorLog(t), (e, t) => e.TensorLog(t), ParityTol.Ulp(64, 1e-6),
            OpInput.RandPositive(202, s, 0.1, 8.0));
        yield return U("TensorSqrt", "arithmetic", (e, t) => e.TensorSqrt(t), (e, t) => e.TensorSqrt(t), ParityTol.Ulp(8, 1e-6),
            OpInput.RandPositive(203, s, 0.01, 8.0));

        // Binary elementwise.
        var a = OpInput.Rand(210, s);
        var b = OpInput.Rand(211, s);
        var bnz = OpInput.Rand(212, s, 0.5, 2.0); // non-zero divisor
        yield return B("TensorSubtract", "arithmetic", (e, x, y) => e.TensorSubtract(x, y), (e, x, y) => e.TensorSubtract(x, y), ParityTol.Exact, a, b);
        yield return B("TensorMultiply", "arithmetic", (e, x, y) => e.TensorMultiply(x, y), (e, x, y) => e.TensorMultiply(x, y), ParityTol.Ulp(2, 1e-6), a, b);
        yield return B("TensorDivide", "arithmetic", (e, x, y) => e.TensorDivide(x, y), (e, x, y) => e.TensorDivide(x, y), ParityTol.Ulp(4, 1e-6), a, bnz);

        // Reductions (summation order differs → relative bound; Max is selection → tight).
        var red = OpInput.Rand(220, new[] { 4, 32 });
        yield return new OpCase("ReduceSum[4,32]", "reduction",
            e => e.ReduceSum(red.F(), null, false), e => e.ReduceSum(red.D(), null, false), ParityTol.Accum(1e-3), opMethod: "ReduceSum");
        yield return new OpCase("ReduceMean[4,32;ax1]", "reduction",
            e => e.ReduceMean(red.F(), new[] { 1 }, false), e => e.ReduceMean(red.D(), new[] { 1 }, false), ParityTol.Accum(1e-3), opMethod: "ReduceMean");
        yield return new OpCase("ReduceMax[4,32;ax1]", "reduction",
            e => e.ReduceMax(red.F(), new[] { 1 }, false), e => e.ReduceMax(red.D(), new[] { 1 }, false), ParityTol.Ulp(0, 1e-6), opMethod: "ReduceMax");
        var residentMax = OpInput.Rand(221, new[] { 2, 3, 4 });
        var residentMaxGrad = OpInput.From(new[] { 1.25, -2.5, 4.0 }, new[] { 3 });
        yield return new OpCase("ReduceMax[2,3,4;all]", "reduction",
            e => e.ReduceMax(residentMax.F(), Array.Empty<int>(), false),
            e => e.ReduceMax(residentMax.D(), Array.Empty<int>(), false),
            ParityTol.Exact, opMethod: "ReduceMax");
        yield return new OpCase("ReduceMaxWithTensorIndices[2,3,4;ax0,2]", "reduction",
            e => e.ReduceMaxWithTensorIndices(residentMax.F(), new[] { 0, 2 }, false, out _),
            e => e.ReduceMaxWithTensorIndices(residentMax.D(), new[] { 0, 2 }, false, out _),
            ParityTol.Exact, opMethod: "ReduceMaxWithTensorIndices")
        { GraphCaptureExpectation = GraphCaptureExpectation.HeterogeneousOutput };
        yield return new OpCase("ReduceMaxBackwardWithTensorIndices[2,3,4;ax0,2]", "reduction",
            e =>
            {
                e.ReduceMaxWithTensorIndices(residentMax.F(), new[] { 0, 2 }, false, out var indices);
                return e.ReduceMaxBackwardWithTensorIndices(
                    residentMaxGrad.F(), indices, new[] { 2, 3, 4 }, new[] { 0, 2 });
            },
            e =>
            {
                e.ReduceMaxWithTensorIndices(residentMax.D(), new[] { 0, 2 }, false, out var indices);
                return e.ReduceMaxBackwardWithTensorIndices(
                    residentMaxGrad.D(), indices, new[] { 2, 3, 4 }, new[] { 0, 2 });
            },
            ParityTol.Exact, opMethod: "ReduceMaxBackwardWithTensorIndices", graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel,
            graphCaptureSignatureConstraint: GraphCaptureSignatureConstraint.HeterogeneousInput)
        { GraphCaptureExpectation = GraphCaptureExpectation.BackwardKernel };
    }

    // Second elementwise batch: the broad Tensor* unary math/activation family + softmax variants.
    public static IEnumerable<OpCase> Elementwise2()
    {
        var s = new[] { 4, 64 };
        var x = OpInput.Rand(300, s, -4.0, 4.0);
        var pos = OpInput.RandPositive(301, s, 0.2, 6.0);

        // Rounding / sign — exact (integer-valued results, identical scalar math).
        yield return U("TensorFloor", "arithmetic", (e, t) => e.TensorFloor(t), (e, t) => e.TensorFloor(t), ParityTol.Exact, x);
        yield return U("TensorCeiling", "arithmetic", (e, t) => e.TensorCeiling(t), (e, t) => e.TensorCeiling(t), ParityTol.Exact, x);
        yield return U("TensorRound", "arithmetic", (e, t) => e.TensorRound(t), (e, t) => e.TensorRound(t), ParityTol.Exact, x);
        yield return U("TensorSign", "arithmetic", (e, t) => e.TensorSign(t), (e, t) => e.TensorSign(t), ParityTol.Exact, x);
        // #775: was quarantined — the GPU frac_kernel under-wrote its output (scalar kernel launched
        // with size/4 work items by ExecuteActivation, which assumes float4) leaving 3/4 uninitialized
        // → nondeterministic garbage. Fixed by vectorizing frac_kernel to float4; now bit-clean.
        yield return U("TensorFrac", "arithmetic", (e, t) => e.TensorFrac(t), (e, t) => e.TensorFrac(t), ParityTol.Ulp(4, 1e-6), x);
        yield return U("TensorReciprocal", "arithmetic", (e, t) => e.TensorReciprocal(t), (e, t) => e.TensorReciprocal(t), ParityTol.Ulp(8, 1e-6), pos);

        // Transcendental unary math.
        yield return U("TensorCosh", "arithmetic", (e, t) => e.TensorCosh(t), (e, t) => e.TensorCosh(t), ParityTol.Ulp(64, 1e-6), x);
        yield return U("TensorSinh", "arithmetic", (e, t) => e.TensorSinh(t), (e, t) => e.TensorSinh(t), ParityTol.Ulp(64, 1e-6), x);
        yield return U("TensorErfc", "arithmetic", (e, t) => e.TensorErfc(t), (e, t) => e.TensorErfc(t), ParityTol.Ulp(256, 1e-5), x);
        yield return U("TensorLgamma", "arithmetic", (e, t) => e.TensorLgamma(t), (e, t) => e.TensorLgamma(t), ParityTol.Ulp(256, 1e-5), pos);
        yield return U("TensorDigamma", "arithmetic", (e, t) => e.TensorDigamma(t), (e, t) => e.TensorDigamma(t), ParityTol.Ulp(256, 1e-5), pos);

        // Activation family (Tensor* variants).
        yield return U("TensorTanh", "activation", (e, t) => e.TensorTanh(t), (e, t) => e.TensorTanh(t), ParityTol.Ulp(16, 1e-6), x);
        yield return U("TensorSigmoid", "activation", (e, t) => e.TensorSigmoid(t), (e, t) => e.TensorSigmoid(t), ParityTol.Ulp(16, 1e-6), x);
        yield return U("TensorGELU", "activation", (e, t) => e.TensorGELU(t), (e, t) => e.TensorGELU(t), ParityTol.Ulp(256, 2e-5), x);
        yield return U("TensorMish", "activation", (e, t) => e.TensorMish(t), (e, t) => e.TensorMish(t), ParityTol.Ulp(64, 1e-6), x);
        yield return U("TensorReLU", "activation", (e, t) => e.TensorReLU(t), (e, t) => e.TensorReLU(t), ParityTol.Exact, x);
        yield return U("TensorReLU6", "activation", (e, t) => e.TensorReLU6(t), (e, t) => e.TensorReLU6(t), ParityTol.Exact, x);
        yield return U("TensorSiLU", "activation", (e, t) => e.TensorSiLU(t), (e, t) => e.TensorSiLU(t), ParityTol.Ulp(64, 1e-6), x);
        yield return U("TensorHardSigmoid", "activation", (e, t) => e.TensorHardSigmoid(t), (e, t) => e.TensorHardSigmoid(t), ParityTol.Ulp(8, 1e-6), x);
        yield return U("TensorHardSwish", "activation", (e, t) => e.TensorHardSwish(t), (e, t) => e.TensorHardSwish(t), ParityTol.Ulp(8, 1e-6), x);

        // Softmax family (accumulation over an axis).
        var sm = OpInput.Rand(302, s, -4.0, 4.0);
        yield return new OpCase("TensorSoftmax[4,64]", "activation",
            e => e.TensorSoftmax(sm.F(), -1), e => e.TensorSoftmax(sm.D(), -1), ParityTol.Accum(1e-3), opMethod: "TensorSoftmax");
        yield return new OpCase("TensorLogSoftmax[4,64]", "activation",
            e => e.TensorLogSoftmax(sm.F(), -1), e => e.TensorLogSoftmax(sm.D(), -1), ParityTol.Accum(1e-3), opMethod: "TensorLogSoftmax");
        yield return new OpCase("TensorSoftmaxRows[4,64]", "activation",
            e => e.TensorSoftmaxRows(sm.F()), e => e.TensorSoftmaxRows(sm.D()), ParityTol.Accum(1e-3), opMethod: "TensorSoftmaxRows");
    }

    public static IEnumerable<OpCase> ViTPath()
    {
        // --- Elementwise, must be bit-identical (identical scalar math, no accumulation) ---
        {
            var a = OpInput.Rand(1, new[] { 2, 64 });
            var b = OpInput.Rand(2, new[] { 2, 64 });
            yield return new OpCase("Add[2,64]", "arithmetic",
                e => e.TensorAdd(a.F(), b.F()), e => e.TensorAdd(a.D(), b.D()), ParityTol.Exact, opMethod: "TensorAdd");
        }
        {
            var a = OpInput.Rand(3, new[] { 2, 64 });
            yield return new OpCase("Reshape[2,64->128]", "shape",
                e => e.Reshape(a.F(), new[] { 128 }), e => e.Reshape(a.D(), new[] { 128 }), ParityTol.Exact, opMethod: "Reshape") { GpuProbeExpectation = GpuProbeExpectation.MetadataOnly };
        }

        // --- Accumulation ops (summation order differs across engines → relative bound) ---
        {
            var a = OpInput.Rand(4, new[] { 8, 32 });
            var b = OpInput.Rand(5, new[] { 32, 16 });
            yield return new OpCase("MatMul[8x32x16]", "matmul",
                e => e.TensorMatMul(a.F(), b.F()), e => e.TensorMatMul(a.D(), b.D()), ParityTol.Accum(1e-3), opMethod: "TensorMatMul");
        }
        {
            var a = OpInput.Rand(6, new[] { 4, 16 }, -4.0, 4.0);
            yield return new OpCase("Softmax[4,16]", "activation",
                e => e.Softmax(a.F(), -1), e => e.Softmax(a.D(), -1), ParityTol.Accum(1e-3));
        }
        {
            var x = OpInput.Rand(9, new[] { 4, 64 });
            var g = OpInput.Rand(10, new[] { 64 }, 0.5, 1.5);
            var b = OpInput.Rand(11, new[] { 64 }, -0.2, 0.2);
            yield return new OpCase("LayerNorm[4,64]", "norm",
                e => { var r = e.LayerNorm(x.F(), g.F(), b.F(), 1e-5, out _, out _); return r; },
                e => { var r = e.LayerNorm(x.D(), g.D(), b.D(), 1e-5, out _, out _); return r; },
                ParityTol.Accum(1e-3));
        }
        {
            // Patch-embed proxy: [1,3,16,16] conv with a 4×4 stride-4 kernel → [1,8,4,4].
            var x = OpInput.Rand(12, new[] { 1, 3, 16, 16 });
            var k = OpInput.Rand(13, new[] { 8, 3, 4, 4 });
            yield return new OpCase("Conv2D[1,3,16,16;k8x3x4x4;s4]", "conv",
                e => e.Conv2D(x.F(), k.F(), 4, 0, 1), e => e.Conv2D(x.D(), k.D(), 4, 0, 1), ParityTol.Accum(1e-3), opMethod: "Conv2D");
        }

        // --- Elementwise transcendentals (a few ULP of per-element rounding) ---
        {
            // NOTE (#775): the CPU and GPU GELU disagree by up to ~7e-6 in the near-zero flat
            // region (GPU flushes small outputs to 0 vs CPU's erf-exact tiny value; the oracle
            // shows GPU drifts further from truth). That is negligible in isolation but is exactly
            // the kind of small ViT forward delta BCE-with-logits amplifies — hence the wider
            // near-zero floor here, WITH the report capturing the ULP/oracle drift for follow-up.
            var a = OpInput.Rand(7, new[] { 4, 64 }, -6.0, 6.0);
            yield return new OpCase("GELU[4,64]", "activation",
                e => e.GELU(a.F()), e => e.GELU(a.D()), ParityTol.Ulp(256, 2e-5));
        }
        {
            // GELUInto is the COMPILED / GraphMode training-path GELU kernel (the one #775's
            // diverging CpuEngine training runs). Deliberately includes near-zero inputs where the
            // old 2·sigmoid(2z)−1 cancellation corrupted the result. Now unified onto the stable
            // x·sigmoid kernel, so it must match the eager GELU + oracle tightly.
            var a = OpInput.Rand(7, new[] { 4, 64 }, -6.0, 6.0);
            yield return new OpCase("GELUInto[4,64]", "activation",
                e => { var dst = new Tensor<float>((int[])a.Shape.Clone()); e.GELUInto(dst, a.F()); return dst; },
                e => { var dst = new Tensor<double>((int[])a.Shape.Clone()); e.GELUInto(dst, a.D()); return dst; },
                ParityTol.Ulp(256, 2e-5), opMethod: "GELU"); // credits GELU; GELUInto is a void Into-variant
        }
        {
            var a = OpInput.Rand(8, new[] { 4, 64 }, -8.0, 8.0);
            yield return new OpCase("Sigmoid[4,64]", "activation",
                e => e.Sigmoid(a.F()), e => e.Sigmoid(a.D()), ParityTol.Ulp(64, 1e-6));
        }

        // --- Backward ops are first-class IEngine ops; their CPU/GPU parity IS backward parity ---
        {
            var go = OpInput.Rand(20, new[] { 4, 64 });
            var input = OpInput.Rand(21, new[] { 4, 64 });
            yield return new OpCase("ReluBackward[4,64]", "activation-bwd",
                e => e.ReluBackward(go.F(), input.F()), e => e.ReluBackward(go.D(), input.D()), ParityTol.Ulp(4, 1e-6),
                graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        }
        {
            var go = OpInput.Rand(22, new[] { 4, 64 });
            var outp = OpInput.Rand(23, new[] { 4, 64 }, 0.05, 0.95);
            yield return new OpCase("SigmoidBackward[4,64]", "activation-bwd",
                e => e.SigmoidBackward(go.F(), outp.F()), e => e.SigmoidBackward(go.D(), outp.D()), ParityTol.Ulp(16, 1e-6),
                graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        }
        {
            var go = OpInput.Rand(24, new[] { 4, 64 });
            var outp = OpInput.Rand(25, new[] { 4, 64 }, -0.95, 0.95);
            yield return new OpCase("TanhBackward[4,64]", "activation-bwd",
                e => e.TanhBackward(go.F(), outp.F()), e => e.TanhBackward(go.D(), outp.D()), ParityTol.Ulp(16, 1e-6),
                graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        }
        {
            // Softmax backward needs a valid softmax output (rows sum to 1) as its second arg.
            var go = OpInput.Rand(26, new[] { 4, 16 });
            var logits = OpInput.Rand(27, new[] { 4, 16 }, -4.0, 4.0);
            yield return new OpCase("SoftmaxBackward[4,16]", "activation-bwd",
                e => e.SoftmaxBackward(go.F(), e.Softmax(logits.F(), -1), -1),
                e => e.SoftmaxBackward(go.D(), e.Softmax(logits.D(), -1), -1),
                ParityTol.Accum(1e-3), graphCaptureExpectation: GraphCaptureExpectation.BackwardKernel);
        }
    }

    // Torch op_ forms, advanced indexing, grouped/scaled GEMM and embedding_renorm_ whose operands mix element types
    // (int indices, masks): each must refuse graph capture (HeterogeneousInput) and run as device kernels on a GPU engine.
    // An in-place case writes a clone of its input and returns it.
    private static IEnumerable<OpCase> InPlaceAndIndexParityGaps()
    {
        static Tensor<int> I(int[] values, params int[] shape) => new Tensor<int>((int[])values.Clone(), shape);
        static Tensor<TT> W<TT>(Tensor<TT> source, System.Action<Tensor<TT>> write)
        {
            var target = source.Clone();
            write(target);
            return target;
        }

        var m = OpInput.Rand(5101, new[] { 4, 8 });
        const GraphCaptureSignatureConstraint Hetero = GraphCaptureSignatureConstraint.HeterogeneousInput;

        var addSrc = OpInput.Rand(5102, new[] { 2, 8 });
        yield return new OpCase("TensorIndexAddInPlace[4,8;ax0]", "index",
            e => W(m.F(), t => e.TensorIndexAddInPlace(t, 0, I(new[] { 0, 2 }, 2), addSrc.F())),
            e => W(m.D(), t => e.TensorIndexAddInPlace(t, 0, I(new[] { 0, 2 }, 2), addSrc.D())),
            ParityTol.Ulp(4, 1e-6), opMethod: "TensorIndexAddInPlace", graphCaptureSignatureConstraint: Hetero);
        yield return new OpCase("TensorIndexCopyInPlace[4,8;ax0]", "index",
            e => W(m.F(), t => e.TensorIndexCopyInPlace(t, 0, I(new[] { 0, 2 }, 2), addSrc.F())),
            e => W(m.D(), t => e.TensorIndexCopyInPlace(t, 0, I(new[] { 0, 2 }, 2), addSrc.D())),
            ParityTol.Exact, opMethod: "TensorIndexCopyInPlace", graphCaptureSignatureConstraint: Hetero);
        yield return new OpCase("TensorIndexFillInPlace[4,8;ax0]", "index",
            e => W(m.F(), t => e.TensorIndexFillInPlace(t, 0, I(new[] { 1, 3 }, 2), 0.5f)),
            e => W(m.D(), t => e.TensorIndexFillInPlace(t, 0, I(new[] { 1, 3 }, 2), 0.5)),
            ParityTol.Exact, opMethod: "TensorIndexFillInPlace", graphCaptureSignatureConstraint: Hetero);
        var putSrc = OpInput.Rand(5103, new[] { 3 });
        yield return new OpCase("TensorIndexPutInPlace[4,8;rows+cols]", "index",
            e => W(m.F(), t => e.TensorIndexPutInPlace(t, new[] { I(new[] { 0, 1, 2 }, 3), I(new[] { 0, 2, 4 }, 3) }, putSrc.F(), false)),
            e => W(m.D(), t => e.TensorIndexPutInPlace(t, new[] { I(new[] { 0, 1, 2 }, 3), I(new[] { 0, 2, 4 }, 3) }, putSrc.D(), false)),
            ParityTol.Exact, opMethod: "TensorIndexPutInPlace", graphCaptureSignatureConstraint: Hetero);
        var reduceSrc = OpInput.Rand(5104, new[] { 3, 8 });
        yield return new OpCase("TensorIndexReduceInPlace[4,8;sum]", "index",
            e => W(m.F(), t => e.TensorIndexReduceInPlace(t, 0, I(new[] { 0, 2, 0 }, 3), reduceSrc.F(), ScatterReduceMode.Sum)),
            e => W(m.D(), t => e.TensorIndexReduceInPlace(t, 0, I(new[] { 0, 2, 0 }, 3), reduceSrc.D(), ScatterReduceMode.Sum)),
            ParityTol.Ulp(4, 1e-6), opMethod: "TensorIndexReduceInPlace", graphCaptureSignatureConstraint: Hetero);
        var srIdx = new int[24]; for (int i = 0; i < 24; i++) srIdx[i] = (i * 5) % 4;
        yield return new OpCase("TensorScatterReduceInPlace[4,8;sum]", "index",
            e => W(m.F(), t => e.TensorScatterReduceInPlace(t, 0, I(srIdx, 3, 8), reduceSrc.F(), ScatterReduceMode.Sum, true)),
            e => W(m.D(), t => e.TensorScatterReduceInPlace(t, 0, I(srIdx, 3, 8), reduceSrc.D(), ScatterReduceMode.Sum, true)),
            ParityTol.Ulp(4, 1e-6), opMethod: "TensorScatterReduceInPlace", graphCaptureSignatureConstraint: Hetero);
        var sd = OpInput.Rand(5105, new[] { 4, 6 });
        var sv = OpInput.Rand(5106, new[] { 4, 6 });
        yield return new OpCase("ScatterInPlace[4,6;idx6;axis1]", "index",
            e => W(sd.F(), t => e.ScatterInPlace(t, I(new[] { 5, 3, 1, 4, 2, 0 }, 6), sv.F(), 1)),
            e => W(sd.D(), t => e.ScatterInPlace(t, I(new[] { 5, 3, 1, 4, 2, 0 }, 6), sv.D(), 1)),
            ParityTol.Exact, opMethod: "ScatterInPlace", graphCaptureSignatureConstraint: Hetero);
        var scatterValues = OpInput.Rand(5107, new[] { 4, 8 });
        yield return new OpCase("ScatterAddInPlace[4,8;values;d0]", "index",
            e => W(m.F(), t => e.ScatterAddInPlace(t, I(new[] { 0, 1, 1, 3 }, 4), scatterValues.F(), 0)),
            e => W(m.D(), t => e.ScatterAddInPlace(t, I(new[] { 0, 1, 1, 3 }, 4), scatterValues.D(), 0)),
            ParityTol.Ulp(8, 1e-6), opMethod: "ScatterAddInPlace", graphCaptureSignatureConstraint: Hetero);
        var bits = new Bit[24]; for (int i = 0; i < 24; i++) bits[i] = (i % 2) == 0;
        var msSrc = OpInput.Rand(5108, new[] { 12 });
        yield return new OpCase("TensorMaskedScatterInPlace[4,6;checker]", "index",
            e => W(sd.F(), t => e.TensorMaskedScatterInPlace(t, new Tensor<Bit>((Bit[])bits.Clone(), new[] { 4, 6 }), msSrc.F())),
            e => W(sd.D(), t => e.TensorMaskedScatterInPlace(t, new Tensor<Bit>((Bit[])bits.Clone(), new[] { 4, 6 }), msSrc.D())),
            ParityTol.Exact, opMethod: "TensorMaskedScatterInPlace", graphCaptureSignatureConstraint: Hetero);
        var bools = new bool[24]; for (int i = 0; i < 24; i++) bools[i] = (i % 3) == 0;
        yield return new OpCase("TensorMaskedFillInPlace[4,6;bool]", "index",
            e => W(sd.F(), t => e.TensorMaskedFillInPlace(t, new Tensor<bool>((bool[])bools.Clone(), new[] { 4, 6 }), 0f)),
            e => W(sd.D(), t => e.TensorMaskedFillInPlace(t, new Tensor<bool>((bool[])bools.Clone(), new[] { 4, 6 }), 0.0)),
            ParityTol.Exact, opMethod: "TensorMaskedFillInPlace", graphCaptureSignatureConstraint: Hetero,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorMaskedFillInPlace_Tensor_T_Tensor_Boolean_T);
        yield return new OpCase("TensorMaskedFillInPlace[4,6;bit]", "index",
            e => W(sd.F(), t => e.TensorMaskedFillInPlace(t, new Tensor<Bit>((Bit[])bits.Clone(), new[] { 4, 6 }), 0f)),
            e => W(sd.D(), t => e.TensorMaskedFillInPlace(t, new Tensor<Bit>((Bit[])bits.Clone(), new[] { 4, 6 }), 0.0)),
            ParityTol.Exact, opMethod: "TensorMaskedFillInPlace", graphCaptureSignatureConstraint: Hetero,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorMaskedFillInPlace_Tensor_T_Tensor_Bit_T);
        var putVals = OpInput.Rand(5109, new[] { 3 });
        yield return new OpCase("TensorPutInPlace[4,8;flat3]", "index",
            e => W(m.F(), t => e.TensorPutInPlace(t, I(new[] { 0, 10, 25 }, 3), putVals.F())),
            e => W(m.D(), t => e.TensorPutInPlace(t, I(new[] { 0, 10, 25 }, 3), putVals.D())),
            ParityTol.Exact, opMethod: "TensorPutInPlace", graphCaptureSignatureConstraint: Hetero);
        var lx = OpInput.Rand(5110, new[] { 3, 4 });
        var le = new int[12]; for (int i = 0; i < 12; i++) le[i] = (i % 5) - 2;
        yield return new OpCase("TensorLdexpInPlace[3,4]", "math",
            e => W(lx.F(), t => e.TensorLdexpInPlace(t, I(le, 3, 4))),
            e => W(lx.D(), t => e.TensorLdexpInPlace(t, I(le, 3, 4))),
            ParityTol.Ulp(2, 1e-6), opMethod: "TensorLdexpInPlace", graphCaptureSignatureConstraint: Hetero);

        var x = OpInput.Rand(5111, new[] { 2, 3, 4 });
        yield return new OpCase("TensorIndex[2,3,4;adv0,2]", "index",
            e => e.TensorIndex(x.F(), new Tensor<int>?[] { I(new[] { 1, 0 }, 2), null, I(new[] { 3, 1 }, 2) }),
            e => e.TensorIndex(x.D(), new Tensor<int>?[] { I(new[] { 1, 0 }, 2), null, I(new[] { 3, 1 }, 2) }),
            ParityTol.Exact, opMethod: "TensorIndex", graphCaptureSignatureConstraint: Hetero,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorIndex_Tensor_T_Tensor_Int32Array);
        var maskBools = new[] { true, false, true, false, true, true };
        yield return new OpCase("TensorIndex[2,3,4;mask2x3]", "index",
            e => e.TensorIndex(x.F(), new Tensor<bool>((bool[])maskBools.Clone(), new[] { 2, 3 })),
            e => e.TensorIndex(x.D(), new Tensor<bool>((bool[])maskBools.Clone(), new[] { 2, 3 })),
            ParityTol.Exact, opMethod: "TensorIndex", graphCaptureSignatureConstraint: Hetero,
            graphCaptureSignatureOverload: GraphCaptureSignatureOverload.TensorIndex_Tensor_T_Tensor_Boolean);

        var ga = OpInput.Rand(5112, new[] { 12, 8 });
        var gb = OpInput.Rand(5113, new[] { 2, 8, 4 });
        yield return new OpCase("TensorGroupedMatMul[12,8x2,8,4;offs]", "matmul",
            e => e.TensorGroupedMatMul(ga.F(), gb.F(), I(new[] { 4, 12 }, 2)),
            e => e.TensorGroupedMatMul(ga.D(), gb.D(), I(new[] { 4, 12 }, 2)),
            ParityTol.Accum(1e-4), opMethod: "TensorGroupedMatMul", graphCaptureSignatureConstraint: Hetero);
        var gsa = OpInput.Rand(5114, new[] { 12 });
        var gsb = OpInput.Rand(5115, new[] { 2, 4 });
        yield return new OpCase("TensorScaledGroupedMatMul[rowwise;offs]", "matmul",
            e => e.TensorScaledGroupedMatMul(ga.F(), gb.F(), gsa.F(), ScalingRecipe.RowWise, gsb.F(), ScalingRecipe.RowWise, offsets: I(new[] { 4, 12 }, 2)),
            e => e.TensorScaledGroupedMatMul(ga.D(), gb.D(), gsa.D(), ScalingRecipe.RowWise, gsb.D(), ScalingRecipe.RowWise, offsets: I(new[] { 4, 12 }, 2)),
            ParityTol.Accum(1e-4), opMethod: "TensorScaledGroupedMatMul", graphCaptureSignatureConstraint: Hetero);

        var emb = OpInput.Rand(5116, new[] { 6, 4 });
        yield return new OpCase("TensorEmbeddingRenormInPlace[6,4;max0.5]", "index",
            e => W(emb.F(), t => e.TensorEmbeddingRenormInPlace(t, I(new[] { 0, 2, 2, 5 }, 4), 0.5)),
            e => W(emb.D(), t => e.TensorEmbeddingRenormInPlace(t, I(new[] { 0, 2, 2, 5 }, 4), 0.5)),
            ParityTol.Ulp(8, 1e-6), opMethod: "TensorEmbeddingRenormInPlace", graphCaptureSignatureConstraint: Hetero);
    }
}
#endif
