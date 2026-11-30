#nullable enable
#if NETCOREAPP
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

public class Persistent3DWeightResidencyTests
{
    private static Tensor<float> MakeTensor(int seed, params int[] shape)
    {
        int total = 1;
        for (int i = 0; i < shape.Length; i++) total *= shape[i];
        var data = new float[total];
        var rng = new Random(seed);
        for (int i = 0; i < total; i++)
            data[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
        return new Tensor<float>(data, shape);
    }

    [Fact]
    public void Moe3D_Conv1D_Conv3D_GroupedMatMul_Embedding_RMSNorm_ZeroReuploadAfterDropActivationCache()
    {
        var (engine, _, state) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: true);
        using (engine)
        {
            // 1. 3D MoE weights + selection bias
            var moeBias = MakeTensor(101, 4);
            var moeW1 = MakeTensor(102, 4, 8, 12);
            var moeW3 = MakeTensor(103, 4, 8, 12);
            var moeW2 = MakeTensor(104, 4, 12, 8);
            engine.RegisterPersistentTensor(moeBias, PersistentTensorRole.Biases);
            engine.RegisterPersistentTensor(moeW1, PersistentTensorRole.Weights);
            engine.RegisterPersistentTensor(moeW3, PersistentTensorRole.Weights);
            engine.RegisterPersistentTensor(moeW2, PersistentTensorRole.Weights);

            // 2. 3D Conv1D kernel [outC, inC, K]
            var conv1dKernel = MakeTensor(201, 6, 4, 3);
            engine.RegisterPersistentTensor(conv1dKernel, PersistentTensorRole.Weights);

            // 3. 5D Conv3D kernel [outC, inC, kD, kH, kW]
            var conv3dKernel = MakeTensor(301, 3, 2, 2, 2, 2);
            engine.RegisterPersistentTensor(conv3dKernel, PersistentTensorRole.Weights);

            // 4. 3D GroupedRowsMatMul weights [G, K, N] + bias [G, N]
            var groupedW = MakeTensor(401, 3, 8, 6);
            var groupedBias = MakeTensor(402, 3, 6);
            engine.RegisterPersistentTensor(groupedW, PersistentTensorRole.Weights);
            engine.RegisterPersistentTensor(groupedBias, PersistentTensorRole.Biases);

            // 5. Embedding table [V, D] (17 * 8 = 136 floats, distinct from all activation sizes)
            var embeddingTable = MakeTensor(501, 17, 8);
            engine.RegisterPersistentTensor(embeddingTable, PersistentTensorRole.Embeddings);

            // 6. RMSNorm gamma [D] + FusedLinearReLU weight [D, F] + bias [F]
            var rmsGamma = MakeTensor(601, 8);
            var fusedW = MakeTensor(701, 8, 10);
            var fusedB = MakeTensor(702, 10);
            engine.RegisterPersistentTensor(rmsGamma, PersistentTensorRole.NormalizationParams);
            engine.RegisterPersistentTensor(fusedW, PersistentTensorRole.Weights);
            engine.RegisterPersistentTensor(fusedB, PersistentTensorRole.Biases);

            // Pass 1: run all ops with fresh activations
            var moeX1 = MakeTensor(11, 4, 8);
            var moeScores1 = MakeTensor(12, 4, 4);
            var moeY1 = MixtureOfExperts.SwiGluExperts(engine, moeX1, moeScores1, moeBias, moeW1, moeW3, moeW2, 2, 1, out _);
            Assert.Equal(new[] { 4, 8 }, moeY1.Shape.ToArray());

            var conv1dIn1 = MakeTensor(21, 2, 4, 7);
            var conv1dOut1 = engine.Conv1D(conv1dIn1, conv1dKernel, stride: 1, padding: 1, dilation: 1);
            Assert.Equal(new[] { 2, 6, 7 }, conv1dOut1.Shape.ToArray());

            var conv3dIn1 = MakeTensor(31, 1, 2, 4, 4, 4);
            var conv3dOut1 = engine.Conv3D(conv3dIn1, conv3dKernel, stride: 1, padding: 0, dilation: 1);
            Assert.Equal(new[] { 1, 3, 3, 3, 3 }, conv3dOut1.Shape.ToArray());

            var groupedIn1 = MakeTensor(41, 5, 8);
            var groupedEnds = new[] { 2, 4, 5 };
            var groupedOut1 = engine.GroupedRowsMatMul(groupedIn1, groupedW, groupedEnds, transposeB: false, groupedBias);
            Assert.Equal(new[] { 5, 6 }, groupedOut1.Shape.ToArray());

            var embIdx1 = new Tensor<int>(new[] { 1, 5, 9, 14 }, new[] { 4 });
            var embOut1 = engine.Embedding(embIdx1, embeddingTable);
            Assert.Equal(new[] { 4, 8 }, embOut1.Shape.ToArray());

            var normOut1 = engine.RMSNorm(embOut1, rmsGamma, 1e-5, out _);
            var fusedOut1 = engine.FusedLinearReLU(normOut1, fusedW, fusedB);
            Assert.Equal(new[] { 4, 10 }, fusedOut1.Shape.ToArray());

            Assert.True(state.FloatHostUploadCount >= 11, "First pass should upload persistent weights and inputs.");

            // Evict activation cache completely (simulates inference/eval step boundary).
            engine.DropActivationCache();
            state.ResetCounters();

            // Pass 2: brand-new activation inputs, same persistent weights.
            // Only the 4 float activation inputs (moeX2 [32], moeScores2 [16], conv1dIn2 [56],
            // conv3dIn2 [128], groupedIn2 [40] = 5 float activation tensors) may upload;
            // ZERO persistent weights/biases/norms/tables may re-upload!
            var moeX2 = MakeTensor(81, 4, 8);
            var moeScores2 = MakeTensor(82, 4, 4);
            var moeY2 = MixtureOfExperts.SwiGluExperts(engine, moeX2, moeScores2, moeBias, moeW1, moeW3, moeW2, 2, 1, out _);

            var conv1dIn2 = MakeTensor(83, 2, 4, 7);
            var conv1dOut2 = engine.Conv1D(conv1dIn2, conv1dKernel, stride: 1, padding: 1, dilation: 1);

            var conv3dIn2 = MakeTensor(84, 1, 2, 4, 4, 4);
            var conv3dOut2 = engine.Conv3D(conv3dIn2, conv3dKernel, stride: 1, padding: 0, dilation: 1);

            var groupedIn2 = MakeTensor(85, 5, 8);
            var groupedOut2 = engine.GroupedRowsMatMul(groupedIn2, groupedW, groupedEnds, transposeB: false, groupedBias);

            var embIdx2 = new Tensor<int>(new[] { 2, 3, 7, 15 }, new[] { 4 });
            var embOut2 = engine.Embedding(embIdx2, embeddingTable);
            var normOut2 = engine.RMSNorm(embOut2, rmsGamma, 1e-5, out _);
            var fusedOut2 = engine.FusedLinearReLU(normOut2, fusedW, fusedB);

            Assert.Equal(5, state.FloatHostUploadCount);
            Assert.Equal(0, state.UploadInPlaceCount);

            // Verify none of the weight sizes (384, 72, 48, 144, 128, 80, 10, 8, 18, 4) were uploaded in Pass 2:
            Assert.DoesNotContain(moeW1.Length, state.FloatUploadSizes);
            Assert.DoesNotContain(conv1dKernel.Length, state.FloatUploadSizes);
            Assert.DoesNotContain(conv3dKernel.Length, state.FloatUploadSizes);
            Assert.DoesNotContain(groupedW.Length, state.FloatUploadSizes);
            Assert.DoesNotContain(embeddingTable.Length, state.FloatUploadSizes);
            Assert.DoesNotContain(rmsGamma.Length, state.FloatUploadSizes);
            Assert.DoesNotContain(fusedW.Length, state.FloatUploadSizes);
            Assert.DoesNotContain(fusedB.Length, state.FloatUploadSizes);

            // Sanity-check results are finite and readable
            Assert.False(float.IsNaN(moeY2.AsSpan()[0]));
            Assert.False(float.IsNaN(conv1dOut2.AsSpan()[0]));
            Assert.False(float.IsNaN(conv3dOut2.AsSpan()[0]));
            Assert.False(float.IsNaN(groupedOut2.AsSpan()[0]));
            Assert.False(float.IsNaN(fusedOut2.AsSpan()[0]));
        }
    }

    [Fact]
    public void GpuLazyInitialized3DWeight_And_PreTouchedActivationWeight_PromoteAndSurviveDropActivationCache()
    {
        var (engine, _, state) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: true);
        using (engine)
        {
            // Case A: GPU-initialized 3D weight whose DataVector.IsLazyAllocated == true (created via GPU op).
            var seedA = MakeTensor(901, 3, 6, 4);
            var seedB = MakeTensor(902, 3, 6, 4);
            var lazy3DWeight = engine.TensorAdd(seedA, seedB);
            Assert.True(lazy3DWeight.DataVector.IsLazyAllocated, "GPU op result should be lazily allocated on host.");

            engine.RegisterPersistentTensor(lazy3DWeight, PersistentTensorRole.Weights);

            // Case B: Weight populated in _activationCache BEFORE RegisterPersistentTensor (via UploadTensorRaw in FusedLinearReLU input).
            var preTouchedWeight = MakeTensor(903, 4, 6);
            var dummyW = MakeTensor(904, 6, 5);
            var dummyB = MakeTensor(905, 5);
            engine.RegisterPersistentTensor(dummyW, PersistentTensorRole.Weights);
            engine.RegisterPersistentTensor(dummyB, PersistentTensorRole.Biases);
            _ = engine.FusedLinearReLU(preTouchedWeight, dummyW, dummyB);
            Assert.True(engine.IsInActivationCache(preTouchedWeight), "preTouchedWeight should sit in _activationCache prior to registration.");
            engine.RegisterPersistentTensor(preTouchedWeight, PersistentTensorRole.Weights);
            Assert.False(engine.IsInActivationCache(preTouchedWeight), "RegisterPersistentTensor must promote _activationCache buffer to _persistentBufferCache.");

            // DropActivationCache must NOT evict/dispose either weight!
            engine.DropActivationCache();
            state.ResetCounters();

            var x1a = MakeTensor(906, 4, 6);
            var x1b = MakeTensor(907, 3, 4);
            var ends = new[] { 2, 3, 4 };
            var outLazy1 = engine.GroupedRowsMatMul(x1a, lazy3DWeight, ends, transposeB: false);
            var outPre1 = engine.TensorMatMul(x1b, preTouchedWeight);

            // Only x1a [24] and x1b [12] should upload! Zero downloads or re-uploads of lazy3DWeight [72] or preTouchedWeight [24 -> check size].
            Assert.Equal(2, state.FloatHostUploadCount);
            Assert.DoesNotContain(lazy3DWeight.Length, state.FloatUploadSizes);
            Assert.Equal(0, state.DownloadCount);

            engine.DropActivationCache();
            state.ResetCounters();

            var x2a = MakeTensor(908, 5, 6);
            var x2b = MakeTensor(909, 2, 4);
            var ends2 = new[] { 2, 4, 5 };
            var outLazy2 = engine.GroupedRowsMatMul(x2a, lazy3DWeight, ends2, transposeB: false);
            var outPre2 = engine.TensorMatMul(x2b, preTouchedWeight);

            // x2a [30] and x2b [8] upload; neither lazy3DWeight [72] nor preTouchedWeight [24] uploads!
            Assert.Equal(2, state.FloatHostUploadCount);
            Assert.DoesNotContain(lazy3DWeight.Length, state.FloatUploadSizes);
            Assert.DoesNotContain(preTouchedWeight.Length, state.FloatUploadSizes);
            Assert.Equal(new[] { 4, 4 }, outLazy1.Shape.ToArray());
            Assert.Equal(new[] { 5, 4 }, outLazy2.Shape.ToArray());
            Assert.Equal(new[] { 3, 6 }, outPre1.Shape.ToArray());
            Assert.Equal(new[] { 2, 6 }, outPre2.Shape.ToArray());
        }
    }

    [Fact]
    public void TransientAttentionMatMulOperands_AreNotPromotedToPersistentCache()
    {
        var (engine, _, state) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: true);
        using (engine)
        {
            var q = MakeTensor(1001, 4, 8);
            var kTransposed = MakeTensor(1002, 8, 4);

            _ = engine.TensorMatMul(q, kTransposed);
            Assert.False(engine.IsRegisteredPersistentOrParameter(kTransposed));

            // Dropping the activation cache evicts transient K^T so a subsequent call re-uploads it rather than pinning VRAM.
            engine.DropActivationCache();
            state.ResetCounters();

            _ = engine.TensorMatMul(q, kTransposed);
            Assert.Equal(2, state.FloatHostUploadCount);
        }
    }

    [Fact]
    public void PreTouchedActivationWeight_MutatedOnCpuBeforeRegisterPersistentTensor_UploadsUpdatedHostValues()
    {
        var (engine, _, _) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset: true);
        using (engine)
        {
            var weight = MakeTensor(1101, 4, 6);
            var dummyW = MakeTensor(1102, 6, 5);
            var dummyB = MakeTensor(1103, 5);
            engine.RegisterPersistentTensor(dummyW, PersistentTensorRole.Weights);
            engine.RegisterPersistentTensor(dummyB, PersistentTensorRole.Biases);

            // Populate weight in _activationCache at version V1.
            _ = engine.FusedLinearReLU(weight, dummyW, dummyB);
            Assert.True(engine.IsInActivationCache(weight), "weight should sit in _activationCache at V1 before mutation.");

            // Mutate weight on CPU (bumps GpuCacheVersion to V2 while V1 buffer still resides in _activationCache).
            weight[0, 0] += 10.0f;
            weight[3, 5] -= 7.5f;

            // RegisterPersistentTensor must NOT promote the stale V1 activation buffer!
            engine.RegisterPersistentTensor(weight, PersistentTensorRole.Weights);
            Assert.False(engine.IsInActivationCache(weight), "Stale activation cache entry should be evicted during registration.");
            engine.DropActivationCache();

            var x = MakeTensor(1104, 3, 4);
            var gpuOut = engine.TensorMatMul(x, weight);
            var cpuOut = new CpuEngine().TensorMatMul(x, weight);

            var gpuArr = gpuOut.ToArray();
            var cpuArr = cpuOut.ToArray();
            Assert.Equal(cpuArr.Length, gpuArr.Length);
            for (int i = 0; i < cpuArr.Length; i++)
            {
                Assert.True(
                    Math.Abs(cpuArr[i] - gpuArr[i]) <= 1e-4f,
                    $"Mismatch at index {i}: expected V2 CPU value {cpuArr[i]}, got GPU value {gpuArr[i]} (stale V1 promotion regression).");
            }
        }
    }
}
#endif
