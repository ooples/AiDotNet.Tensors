#if NET7_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// #1811 "full async engine API": every task-returning kernel the WebGPU backend has is an async engine operation's
/// kernel (<c>[AwaitableKernel]</c> on an <see cref="IAsyncEngine"/> member), or is declared not to be an eager engine
/// operation with a reason (<c>[assembly: AwaitableKernelExclusion]</c>). A WebGPU kernel added without either fails here.
/// </summary>
public sealed class AwaitableKernelCoverageTests
{
    private static readonly Assembly Library = typeof(IAsyncEngine).Assembly;

    // WebGpuBackend's public task-returning kernels: the ones a browser can run without a synchronous wait.
    internal static string[] WebGpuKernels() => typeof(WebGpuBackend)
        .GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly)
        .Where(m => m.Name.EndsWith("Async", StringComparison.Ordinal)
                    && typeof(Task).IsAssignableFrom(m.ReturnType)
                    && m.GetParameters().Any(p => p.ParameterType == typeof(IGpuBuffer)))
        .Select(m => m.Name)
        .OrderBy(n => n, StringComparer.Ordinal)
        .ToArray();

    private static Dictionary<string, List<string>> Twins()
    {
        var twins = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (var method in typeof(IAsyncEngine).GetMethods())
        {
            var attribute = method.GetCustomAttributes().FirstOrDefault(a => a.GetType().Name == "AwaitableKernelAttribute");
            if (attribute is null) continue;
            foreach (var kernel in (string[])attribute.GetType().GetProperty("Kernels")!.GetValue(attribute)!)
            {
                if (!twins.TryGetValue(kernel, out var list)) twins[kernel] = list = new List<string>();
                list.Add(method.Name);
            }
        }
        return twins;
    }

    private static Dictionary<string, string> Exclusions()
        => Library.GetCustomAttributes()
            .Where(a => a.GetType().Name == "AwaitableKernelExclusionAttribute")
            .ToDictionary(a => (string)a.GetType().GetProperty("Kernel")!.GetValue(a)!,
                a => (string)a.GetType().GetProperty("Reason")!.GetValue(a)!, StringComparer.Ordinal);

    [Fact]
    public void Every_webgpu_kernel_has_an_async_engine_twin_or_a_stated_reason_not_to()
    {
        var kernels = WebGpuKernels();
        Assert.NotEmpty(kernels);
        var overloaded = kernels.GroupBy(n => n, StringComparer.Ordinal).Where(g => g.Count() > 1).Select(g => g.Key);
        Assert.True(!overloaded.Any(), "Overloaded WebGPU kernels require a signature-specific twin or exclusion: "
            + string.Join(", ", overloaded));
        var twins = Twins();
        var exclusions = Exclusions();
        var missing = kernels.Where(k => !twins.ContainsKey(k) && !exclusions.ContainsKey(k)).ToArray();
        Assert.True(missing.Length == 0, "WebGPU kernels with no async engine operation: " + string.Join(", ", missing));
        var both = kernels.Where(k => twins.ContainsKey(k) && exclusions.ContainsKey(k)).ToArray();
        Assert.True(both.Length == 0, "Kernels both routed and excluded: " + string.Join(", ", both));
        var unknown = twins.Keys.Concat(exclusions.Keys).Where(k => !kernels.Contains(k)).ToArray();
        Assert.True(unknown.Length == 0, "Names that are not WebGPU kernels: " + string.Join(", ", unknown));
        Assert.All(exclusions, e => Assert.False(string.IsNullOrWhiteSpace(e.Value), e.Key + " has no reason"));
    }

    [Fact]
    public void Every_async_operation_is_the_twin_of_an_engine_operation_and_names_its_kernel()
    {
        var engineNames = new HashSet<string>(typeof(IEngine).GetMethods().Select(m => m.Name), StringComparer.Ordinal);
        foreach (var method in typeof(IAsyncEngine).GetMethods())
        {
            Assert.EndsWith("Async", method.Name);
            Assert.Contains(method.Name.Substring(0, method.Name.Length - "Async".Length), engineNames);
            var attribute = Assert.Single(method.GetCustomAttributes().Where(a => a.GetType().Name == "AwaitableKernelAttribute"));
            var kernels = (string[])attribute.GetType().GetProperty("Kernels")!.GetValue(attribute)!;
            Assert.True(kernels.Length > 0, $"{method.Name} names no WebGPU kernel");
        }
    }
}
#endif
