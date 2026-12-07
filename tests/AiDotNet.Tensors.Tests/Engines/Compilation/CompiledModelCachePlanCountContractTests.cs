using System.Reflection;
using AiDotNet.Tensors.Engines.Compilation;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// Consumers (diagnostics and downstream regression tests) count a model cache's compiled plans through reflection,
/// reading the plan collection fields and a plain "Count" property. The fields became per-precision caches in 0.155.0
/// with an internal Count, which a default (public) property lookup cannot see, so those checks read "no plans".
/// </summary>
public class CompiledModelCachePlanCountContractTests
{
    [Theory]
    [InlineData("_trainingPlans")]
    [InlineData("_inferencePlans")]
    [InlineData("_ownedInputPlans")]
    public void PlanCollection_ExposesAPublicCount_ThatStartsAtZero(string fieldName)
    {
        using var cache = new CompiledModelCache<float>();
        var field = typeof(CompiledModelCache<float>).GetField(fieldName, BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(field);
        object? plans = field.GetValue(cache);
        Assert.NotNull(plans);

        var count = plans.GetType().GetProperty("Count");
        Assert.NotNull(count);
        Assert.Equal(0, (int)(count.GetValue(plans) ?? -1));
    }
}
