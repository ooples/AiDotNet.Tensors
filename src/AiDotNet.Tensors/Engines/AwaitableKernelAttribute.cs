// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Names the task-returning WebGPU kernels (members of <c>WebGpuBackend</c>) an <see cref="IAsyncEngine"/> operation
/// runs on through <see cref="AwaitableGpuTensorEngine"/> (#1811). The coverage test requires every such kernel to be
/// named by an operation here or by an <see cref="AwaitableKernelExclusionAttribute"/>.
/// </summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
internal sealed class AwaitableKernelAttribute : Attribute
{
    public AwaitableKernelAttribute(params string[] kernels) => Kernels = kernels;

    /// <summary>The kernels' method names on <c>WebGpuBackend</c>.</summary>
    public string[] Kernels { get; }
}

/// <summary>
/// A task-returning WebGPU kernel that is not an eager engine operation (a building block of another kernel, a
/// backward pass the tape owns, a backend-only facility), with the reason. See <see cref="AwaitableKernelAttribute"/>.
/// </summary>
[AttributeUsage(AttributeTargets.Assembly, AllowMultiple = true, Inherited = false)]
internal sealed class AwaitableKernelExclusionAttribute : Attribute
{
    public AwaitableKernelExclusionAttribute(string kernel, string reason)
    {
        Kernel = kernel;
        Reason = reason;
    }

    /// <summary>The kernel's method name on <c>WebGpuBackend</c>.</summary>
    public string Kernel { get; }

    /// <summary>Why no async engine operation runs on it.</summary>
    public string Reason { get; }
}
