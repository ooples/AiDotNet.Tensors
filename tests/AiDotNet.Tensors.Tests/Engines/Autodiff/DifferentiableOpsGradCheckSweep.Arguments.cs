using System;
using System.Collections.Generic;
using System.Reflection;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

public partial class DifferentiableOpsGradCheckSweep
{
    /// <summary>
    /// Factories for arguments this sweep knows or guesses for <paramref name="m"/> (closed over <c>double</c>). Each
    /// call builds the same values in new tensors, so an op that writes its arguments can be called again. A factory
    /// may return <c>null</c> or arguments the op rejects.
    /// </summary>
    internal static IEnumerable<Func<object[]?>> ArgumentFactories(MethodInfo m)
    {
        if ((OpCases.TryGetValue($"{m.Name}|{ParamFingerprint(m)}", out var fromTable)
                || OpCases.TryGetValue($"{m.Name}/{m.GetParameters().Length}", out fromTable)
                || OpCases.TryGetValue(m.Name, out fromTable))
            && fromTable is not null)
        {
            var table = fromTable;
            yield return () => table(new Random(1234));
        }
        foreach (var shape in new[] { new[] { 6 }, new[] { 2, 3 }, new[] { 4, 4 }, new[] { 2, 3, 4 }, new[] { 1, 2, 4, 4 }, new[] { 1, 2, 4, 4, 4 } })
            yield return () => BuildArgs(m, shape, new Random(1234), out _);
    }
}
