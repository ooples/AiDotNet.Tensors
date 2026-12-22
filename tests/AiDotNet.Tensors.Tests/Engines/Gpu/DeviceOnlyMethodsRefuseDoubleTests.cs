using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Gpu;

/// <summary>
/// The public device-only methods (<c>...Gpu</c>) compute in single precision and have no CPU version, so they must
/// refuse <c>double</c> instead of returning float-accurate doubles. The methods are found by reflection, so a new one
/// without the check fails here. No GPU is needed: the check comes before anything else in the method.
/// </summary>
public sealed class DeviceOnlyMethodsRefuseDoubleTests
{
    // Device-only by contract, though the name does not say Gpu.
    private static readonly string[] DeviceOnlyWithoutGpuInTheName = { "FusedBiasDropout" };

    private static List<MethodInfo> DeviceOnlyMethods() => typeof(DirectGpuTensorEngine)
        .GetMethods(BindingFlags.Public | BindingFlags.Instance)
        .Where(m => m.IsGenericMethodDefinition && m.GetGenericArguments().Length == 1)
        // An override of a CPU method returns the CPU result for double; only methods without one must refuse.
        .Where(m => m.GetBaseDefinition().DeclaringType == typeof(DirectGpuTensorEngine))
        .Where(m => m.Name.Contains("Gpu") || DeviceOnlyWithoutGpuInTheName.Contains(m.Name))
        .Where(m => m.GetParameters().Select(p => p.ParameterType).Append(m.ReturnType).Any(MentionsTheElementType))
        .OrderBy(m => m.Name, StringComparer.Ordinal)
        .ToList();

    // WithGpuContext<TResult>(Func<..., TResult>) has a result type, not an element type.
    private static bool MentionsTheElementType(Type type)
    {
        if (type.IsByRef || type.IsArray) return type.GetElementType() is { } element && (element.IsGenericParameter || MentionsTheElementType(element));
        if (!type.IsGenericType) return false;
        var definition = type.GetGenericTypeDefinition();
        bool holdsElements = definition == typeof(Tensor<>) || definition == typeof(SparseTensor<>)
            || definition == typeof(Vector<>) || definition == typeof(Matrix<>);
        return type.GetGenericArguments().Any(a => holdsElements && a.IsGenericParameter || MentionsTheElementType(a));
    }

    // The engine without its constructor, which would look for a device. A method that touches the engine before the
    // check fails on it, and the test reports that method.
    private static object EngineWithoutState()
    {
#if NETFRAMEWORK
        var engine = System.Runtime.Serialization.FormatterServices.GetUninitializedObject(typeof(DirectGpuTensorEngine));
#else
        var engine = System.Runtime.CompilerServices.RuntimeHelpers.GetUninitializedObject(typeof(DirectGpuTensorEngine));
#endif
        GC.SuppressFinalize(engine);
        return engine;
    }

    private static Exception? Call(object engine, MethodInfo definition)
    {
        var method = definition.MakeGenericMethod(typeof(double));
        try
        {
            method.Invoke(engine, new object?[method.GetParameters().Length]);
            return null;
        }
        catch (TargetInvocationException ex)
        {
            return ex.InnerException;
        }
    }

    [Fact]
    public void EveryDeviceOnlyMethod_RefusesDouble()
    {
        var methods = DeviceOnlyMethods();
        Assert.True(methods.Count >= 100, $"Only {methods.Count} device-only methods found; the search no longer matches them.");
        var engine = EngineWithoutState();
        var wrong = new List<string>();
        using (new GpuExecutionPolicyScope(GpuExecutionPolicy.Preserve))
        {
            foreach (var method in methods)
            {
                var thrown = Call(engine, method);
                if (thrown is not NotSupportedException || !thrown.Message.Contains("does not accept double"))
                    wrong.Add($"{method}: {thrown?.GetType().Name ?? "returned a result"}");
                else if (!thrown.Message.Contains("float") || !thrown.Message.Contains("CPU engine"))
                    wrong.Add($"{method}: the message does not name float and the CPU engine as the ways out");
            }
        }

        Assert.True(wrong.Count == 0,
            $"{wrong.Count} public device-only method(s) take double without refusing it. Make "
            + "ThrowIfDoubleHasNoCpuVersion<T>(nameof(Method)) the first statement of each:\n" + string.Join("\n", wrong));
    }

    [Fact]
    public void SpeedFirstPolicy_AcceptsDouble()
    {
        var engine = EngineWithoutState();
        using var policy = new GpuExecutionPolicyScope(GpuExecutionPolicy.Default);
        // The engine has no state, so each call still fails, but not because of the element type.
        var refused = DeviceOnlyMethods()
            .Where(m => Call(engine, m) is NotSupportedException ex && ex.Message.Contains("does not accept double"))
            .Select(m => m.Name).ToList();
        Assert.True(refused.Count == 0, "Refuse double although the caller chose speed: " + string.Join(", ", refused));
    }
}
