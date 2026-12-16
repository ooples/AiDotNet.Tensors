namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend : IGpuBufferViews
{
    /// <inheritdoc/>
    // A view is the parent's device pointer plus the offset.
    bool IGpuBufferViews.ViewsAreFreeAtAnyOffset => true;

    /// <inheritdoc/>
    /// <remarks>
    /// A HIP buffer is a device pointer, so a view is the parent's pointer advanced by the offset. It is a
    /// <see cref="HipGpuBuffer"/> like any other, so every backend path accepts it, but it never frees or pools.
    /// </remarks>
    IGpuBuffer? IGpuBufferViews.TryCreateView(IGpuBuffer parent, int elementOffset, int elementCount)
    {
        if (parent is null || parent.Handle == IntPtr.Zero) return null;
        if (elementOffset < 0 || elementCount <= 0 || (long)elementOffset + elementCount > parent.Size) return null;
        // The offset is counted in 4-byte words, so only 4-byte element types are addressed correctly: a view of an
        // 8-byte (or 2-byte) parent would land on the wrong elements and is declined.
        var type = parent.ElementType;
        if (type != GpuElementType.Float32 && type != GpuElementType.Int32) return null;
        var view = HipGpuBuffer.CreateView(parent, parent.Handle + (elementOffset * sizeof(float)), elementCount, this);
        // A view reports its parent's element type, so an int parent's view stays an int buffer.
        ((IRetypableGpuBuffer)view).SetElementType(type);
        return view;
    }
}
