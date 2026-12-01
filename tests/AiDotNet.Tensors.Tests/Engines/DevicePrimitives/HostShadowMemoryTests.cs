using System;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DevicePrimitives;

/// <summary>
/// The host-shadow account sizes an array by its element type, never by Buffer.ByteLength of the array itself
/// (an int, which overflows for arrays past 2 GB such as large logits).
/// </summary>
public class HostShadowMemoryTests
{
    [Fact]
    public void Element_size_comes_from_the_element_type()
    {
        Assert.Equal(4L, HostShadowMemory.ElementBytes(new float[3]));
        Assert.Equal(8L, HostShadowMemory.ElementBytes(new double[5]));
        Assert.Equal(2L, HostShadowMemory.ElementBytes(new ushort[7]));
        Assert.Equal(1L, HostShadowMemory.ElementBytes(new byte[1]));
        Assert.Equal((long)IntPtr.Size, HostShadowMemory.ElementBytes(new object[2]));
        Assert.Equal((long)IntPtr.Size, HostShadowMemory.ElementBytes(new string[2]));
    }

    private enum ByteEnum : byte { A }

    private enum LongEnum : long { A }

    /// <summary>
    /// Value types that are not primitive are stored inline at their managed size. Buffer.ByteLength threw for them,
    /// and they counted as one reference slot: a decimal[] at 8 bytes per element instead of 16, a byte enum at 8
    /// instead of 1.
    /// </summary>
    [Fact]
    public void Non_primitive_value_types_count_their_inline_size()
    {
        Assert.Equal(16L, HostShadowMemory.ElementBytes(new decimal[3]));
        Assert.Equal(1L, HostShadowMemory.ElementBytes(new ByteEnum[3]));
        Assert.Equal(8L, HostShadowMemory.ElementBytes(new LongEnum[3]));
        Assert.Equal(4L, HostShadowMemory.ElementBytes(new DayOfWeek[3]));
        Assert.Equal(16L, HostShadowMemory.ElementBytes(new System.Collections.Generic.KeyValuePair<long, int>[3]));
        Assert.Equal(8L, HostShadowMemory.ElementBytes(new DateTime[3]));
        Assert.Equal(16L, HostShadowMemory.ElementBytes(new Guid[3]));
    }
}
