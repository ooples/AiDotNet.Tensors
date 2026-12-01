// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET7_0_OR_GREATER
namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// Something that can run the functions <c>webgpu-tensors.js</c> exports. In a browser that is the JS runtime, reached
/// through <see cref="WebGpuNativeBindings"/>'s imports. Outside one, a host set on
/// <see cref="WebGpuNativeBindings.Host"/> runs the same module elsewhere, so the WebGPU backend can execute on a
/// desktop WebGPU implementation.
/// </summary>
internal interface IWebGpuJsHost
{
    /// <summary>
    /// Calls the module export named <paramref name="function"/> with the JSON array
    /// <paramref name="argumentsJson"/> as its arguments, waits for it (awaiting a returned promise), and returns its
    /// result as JSON (<c>null</c> for a function that returns nothing). Throws when the module has no such export or
    /// the call fails.
    /// </summary>
    string Invoke(string function, string argumentsJson);

    /// <summary>
    /// Writes <paramref name="bytes"/> into the buffer <paramref name="bufferId"/> at <paramref name="offsetBytes"/>, as
    /// the module's <c>writeBufferBase64</c> does (a length that is not a multiple of four padded with zeros), and
    /// returns once the module has queued the write. The bytes are read before this returns and not kept: a host must
    /// carry them without making a managed copy of the payload (an upload per evicted weight is a copy of the weight).
    /// </summary>
    void WriteBuffer(int bufferId, System.ReadOnlySpan<byte> bytes, int offsetBytes);
}
#endif
