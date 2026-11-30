#nullable enable
#if NETCOREAPP
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

public class OffsetParameterViewZeroReuploadTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SlicedFlatVectorViews_Prefix_Aligned_And_Unaligned_ZeroReuploadAcrossFivePasses_And_RefreshOnFlatMutation(
        bool viewsAreFreeAtAnyOffset)
    {
        var (engine, _, state) = TestBufferViewsMockBackend.CreateEngine(viewsAreFreeAtAnyOffset);
        using (engine)
        {
            // Flat parameter vector (IsParameterBuffer == false!) of length 256 floats (1024 bytes).
            var flatData = new float[256];
            for (int i = 0; i < flatData.Length; i++)
                flatData[i] = ((i % 19) - 9) * 0.05f;
            var flatVector = new Vector<float>(flatData);
            var fullTensor = Tensor<float>.FromVector(flatVector, new[] { 256 });
            Assert.False(fullTensor._storage.IsParameterBuffer);

            // 1. Prefix view at offset == 0 (IsPrefixView, length 32 -> [4, 8]) via Tensor.Slice
            var wPrefix = fullTensor.Slice(0, 0, 32).Reshape(4, 8);
            Assert.Equal(0, wPrefix._storageOffset);
            Assert.False(wPrefix.CoversWholeVector);

            // 2. Unaligned offset view at offset == 17 (68 bytes, NOT 256B-aligned!) via Vector.AsWritableMemory().Slice
            var memUnaligned = flatVector.AsWritableMemory().Slice(17, 24);
            var wUnaligned = Tensor<float>.FromMemory(memUnaligned, new[] { 8, 3 });
            Assert.False(wUnaligned._storage.IsParameterBuffer);

            // 3. 256B-aligned offset view at offset == 64 (256 bytes) via Tensor.Slice (_storageOffset == 64 != 0)
            var wAligned3D = fullTensor.Slice(0, 64, 112).Reshape(2, 4, 6);
            Assert.Equal(64, wAligned3D._storageOffset);
            Assert.False(wAligned3D.CoversWholeVector);

            // 4. Unaligned RMSNorm gamma slice at offset == 121 (length 3)
            var gammaSlice = fullTensor.Slice(0, 121, 124);
            Assert.Equal(121, gammaSlice._storageOffset);

            engine.RegisterPersistentTensor(wPrefix, PersistentTensorRole.Weights);
            engine.RegisterPersistentTensor(wUnaligned, PersistentTensorRole.Weights);
            engine.RegisterPersistentTensor(wAligned3D, PersistentTensorRole.Weights);
            engine.RegisterPersistentTensor(gammaSlice, PersistentTensorRole.NormalizationParams);

            var cpuEngine = new CpuEngine();

            // Run 5 forward passes, dropping activation cache between passes to ensure slices stay persistently cached.
            Tensor<float>? lastGpuOut = null;
            for (int pass = 0; pass < 5; pass++)
            {
                if (pass == 1)
                {
                    state.ResetCounters();
                }

                var x = new Tensor<float>(new float[] { 0.5f, -0.25f, 0.75f, 1.0f, -0.5f, 0.2f, 0.1f, -0.3f }, new[] { 2, 4 });
                var h1 = engine.TensorMatMul(x, wPrefix);          // [2, 8]
                var h2 = engine.TensorMatMul(h1, wUnaligned);      // [2, 3]
                var h3 = engine.RMSNorm(h2, gammaSlice, 1e-5, out _);
                var ends = new[] { 1, 2 };
                var h4 = engine.GroupedRowsMatMul(x, wAligned3D, ends, transposeB: false); // [2, 6]
                lastGpuOut = h3;
                _ = h4;

                engine.DropActivationCache();
            }

            // Passes 2..5 (4 passes): ONLY transient CPU input `x` (length 8, consumed by TensorMatMul + GroupedRowsMatMul = 2x/pass)
            // may upload. ZERO weight/slice uploads (lengths 32, 24, 48, 3, or flat 256), ZERO in-place uploads, ZERO D2D copies!
            Assert.Equal(8, state.FloatHostUploadCount);
            Assert.All(state.FloatUploadSizes, sz => Assert.Equal(8, sz));
            Assert.Equal(0, state.UploadInPlaceCount);
            Assert.Equal(0, state.CopyCallCount);

            // Verify numerical parity with CpuEngine BEFORE mutation
            var xCheck = new Tensor<float>(new float[] { 0.5f, -0.25f, 0.75f, 1.0f, -0.5f, 0.2f, 0.1f, -0.3f }, new[] { 2, 4 });
            var cpuExpectedBefore = cpuEngine.RMSNorm(
                cpuEngine.TensorMatMul(cpuEngine.TensorMatMul(xCheck, wPrefix), wUnaligned),
                gammaSlice, 1e-5, out _);
            Assert.NotNull(lastGpuOut);
            var gpuBeforeArr = lastGpuOut.AsSpan().ToArray();
            var cpuBeforeArr = cpuExpectedBefore.AsSpan().ToArray();
            for (int i = 0; i < cpuBeforeArr.Length; i++)
                Assert.Equal(cpuBeforeArr[i], gpuBeforeArr[i], precision: 4);

            // Now mutate flatVector IN-PLACE (`flatVector[i] = ...`) inside both wPrefix and wUnaligned ranges!
            int versionBefore = wUnaligned.GpuCacheVersion;
            for (int i = 0; i < 32; i++)
                flatVector[i] = 0.25f * ((i % 5) + 1);
            for (int i = 17; i < 41; i++)
                flatVector[i] = -0.3f * ((i % 4) + 1);

            Assert.True(wUnaligned.GpuCacheVersion > versionBefore,
                "In-place mutation of flat Vector<float> must advance shared GpuCacheVersion on sliced views.");
            Assert.True(wPrefix.GpuCacheVersion > 0,
                "In-place mutation of flat Vector<float> must advance GpuCacheVersion on Tensor.Slice views.");

            // Next GPU forward pass must automatically detect the version bump, refresh device data, and match CPU!
            var gpuAfter = engine.RMSNorm(
                engine.TensorMatMul(engine.TensorMatMul(xCheck, wPrefix), wUnaligned),
                gammaSlice, 1e-5, out _);
            var cpuAfter = cpuEngine.RMSNorm(
                cpuEngine.TensorMatMul(cpuEngine.TensorMatMul(xCheck, wPrefix), wUnaligned),
                gammaSlice, 1e-5, out _);

            var gpuAfterArr = gpuAfter.AsSpan().ToArray();
            var cpuAfterArr = cpuAfter.AsSpan().ToArray();
            bool changed = false;
            for (int i = 0; i < cpuAfterArr.Length; i++)
            {
                if (MathF.Abs(gpuAfterArr[i] - gpuBeforeArr[i]) > 1e-3f)
                    changed = true;
                Assert.Equal(cpuAfterArr[i], gpuAfterArr[i], precision: 4);
            }
            Assert.True(changed, "Mutating flatVector in place must change subsequent GPU forward output.");
        }
    }
}
#endif
