// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.Compilation.Codegen.CudaGraph;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>What the resident schedule frees when its backend fails while it is released: no device needed.</summary>
public class GpuResidentScheduleReleaseTests
{
    private sealed class FailingStagingBackend : DelegatingGpuBackend, IOverlappedUploadBackend
    {
        internal FailingStagingBackend() : base(MockDirectGpuBackend.Create(new MockBackendState())) { }

        public override IGpuBuffer AllocateBuffer(float[] values) => new MockGpuBuffer((float[])values.Clone());

        public bool TryUploadOverlapped(float[] data, IGpuBuffer destination) => false;

        public void ReleaseOverlappedUploads(IntPtr destination) => throw new InvalidOperationException("staging failed");
    }

    [Fact]
    public void The_schedules_buffer_is_freed_when_releasing_its_staging_fails()
    {
        var schedule = new GpuResidentScheduleScalars(new FailingStagingBackend());
        var buffer = (MockGpuBuffer)schedule.Buffer;
        Assert.Throws<InvalidOperationException>(schedule.Dispose);
        Assert.Equal(1, buffer.DisposeCount);
    }
}
