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
}
