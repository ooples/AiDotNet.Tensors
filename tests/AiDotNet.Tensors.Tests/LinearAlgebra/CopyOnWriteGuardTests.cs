using System;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>The guard flips a process-wide switch and inspects every sealed storage: nothing may run beside it.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class CopyOnWriteGuardCollection
{
    public const string Name = "CopyOnWriteGuard";
}

/// <summary>
/// <see cref="CopyOnWriteGuard"/> catches a write that reaches copy-on-write shared storage without detaching (the
/// stand-in here is a write through the raw array behind a read accessor, as native code would do), and lets every
/// write through the gate pass.
/// </summary>
[Collection(CopyOnWriteGuardCollection.Name)]
public sealed class CopyOnWriteGuardTests : IDisposable
{
    private readonly bool _wasEnabled = CopyOnWriteGuard.Enabled;

    public CopyOnWriteGuardTests() => CopyOnWriteGuard.Enabled = true;

    public void Dispose() => CopyOnWriteGuard.Enabled = _wasEnabled;

    private static Tensor<float> MakeTensor() => new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 2, 3 });

    // What native code (BLAS, a pinned pointer) does: write the storage without asking for a writable accessor.
    private static void WriteBehindTheGate(Tensor<float> tensor, float value)
    {
        Assert.True(MemoryMarshal.TryGetArray(tensor.ReadFlattened(), out var segment));
        var array = segment.Array ?? throw new InvalidOperationException("The storage is not array-backed.");
        array[segment.Offset] = value;
    }

    [Fact]
    public void WriteThroughTheGate_Passes()
    {
        var source = MakeTensor();
        var clone = (Tensor<float>)source.CloneShared();

        clone[new[] { 0, 0 }] = 42f;

        CopyOnWriteGuard.VerifyAll();
        Assert.Equal(1f, source[new[] { 0, 0 }]);
        Assert.Equal(42f, clone[new[] { 0, 0 }]);
    }

    [Fact]
    public void WriteBehindTheGate_IsCaughtAtTheNextDetachingWrite()
    {
        var source = MakeTensor();
        var clone = (Tensor<float>)source.CloneShared();

        WriteBehindTheGate(clone, -7f);

        var thrown = Assert.Throws<InvalidOperationException>(() => clone[new[] { 1, 1 }] = 9f);
        Assert.Contains("at a detaching write", thrown.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void WriteBehindTheGate_IsCaughtByVerifyAll()
    {
        var source = MakeTensor();
        var clone = (Tensor<float>)source.CloneShared();

        WriteBehindTheGate(source, -7f);

        var thrown = Assert.Throws<InvalidOperationException>(CopyOnWriteGuard.VerifyAll);
        Assert.Contains("at an explicit check", thrown.Message, StringComparison.Ordinal);
        GC.KeepAlive(clone);
    }

    [Fact]
    public void WriteBehindTheGate_IsRecordedWhenASharerReleases()
    {
        var source = MakeTensor();
        var clone = (Tensor<float>)source.CloneShared();

        WriteBehindTheGate(clone, -7f);
        clone.Dispose();   // a dispose must not throw: the guard records the violation instead

        var thrown = Assert.Throws<InvalidOperationException>(CopyOnWriteGuard.VerifyAll);
        Assert.Contains("when a sharer released it", thrown.Message, StringComparison.Ordinal);
        GC.KeepAlive(source);
    }

    [Fact]
    public void GuardOff_SealsNothing()
    {
        CopyOnWriteGuard.Enabled = false;
        var source = MakeTensor();
        var clone = (Tensor<float>)source.CloneShared();

        WriteBehindTheGate(clone, -7f);
        clone[new[] { 1, 1 }] = 9f;   // no seal was recorded, so nothing is checked

        CopyOnWriteGuard.VerifyAll();
    }

    [Fact]
    public void Hash_ComparesExactBits()
    {
        Assert.Equal(CopyOnWriteGuard.Hash<float>(new float[] { 1, 2 }), CopyOnWriteGuard.Hash<float>(new float[] { 1, 2 }));
        Assert.NotEqual(CopyOnWriteGuard.Hash<float>(new[] { 0f }), CopyOnWriteGuard.Hash<float>(new[] { -0f }));
        Assert.NotEqual(CopyOnWriteGuard.Hash<double>(new[] { 0d }), CopyOnWriteGuard.Hash<double>(new[] { -0d }));
        Assert.NotEqual(CopyOnWriteGuard.Hash<float>(new float[] { 1, 2 }), CopyOnWriteGuard.Hash<float>(new float[] { 2, 1 }));
    }
}
