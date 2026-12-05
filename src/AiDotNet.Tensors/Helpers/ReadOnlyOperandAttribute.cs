using System;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Marks a leaf-kernel parameter (an array or a pointer) that the kernel only reads.
/// </summary>
/// <remarks>
/// <para>
/// Engine ops read their operands through read-only accessors (<c>ReadFlattened</c>, <c>ReadMemory</c>), so a copy-on-write
/// clone's shared storage is read without detaching and cannot be written by accident. The SIMD leaf kernels below them
/// keep <c>float[]</c> and pointer parameters for speed on every target framework, so the one hand-off from a read-only
/// memory to an array, <see cref="ReadOnlyKernelArray.Of{T}(ReadOnlyMemory{T})"/>, may only feed a parameter carrying this
/// attribute.
/// </para>
/// <para>
/// The attribute is a checked claim, not a comment: the read-only analyzer (TENS0050) rejects any write through the
/// parameter inside the kernel, including element stores, <c>ref</c>/<c>out</c> arguments, writable spans, copies into it,
/// stores through a pointer pinned from it, and passing it on to a parameter that does not carry the attribute.
/// </para>
/// </remarks>
[AttributeUsage(AttributeTargets.Parameter | AttributeTargets.Field, Inherited = false)]
internal sealed class ReadOnlyOperandAttribute : Attribute
{
}
