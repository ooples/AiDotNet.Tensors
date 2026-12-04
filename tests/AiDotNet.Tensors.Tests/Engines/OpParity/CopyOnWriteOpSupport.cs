// Runtime bridge for the generated per-op copy-on-write facts (GeneratedCopyOnWriteOpTests).
#if NETCOREAPP

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Testing;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.OpParity;

/// <summary>
/// Runs an op's parity cases on the CPU engine through <see cref="CopyOnWriteProbeEngine"/>: every tensor argument of
/// every engine call the case makes is shared with a copy-on-write clone first, and the call fails if a clone changed
/// (a write skipped the detach) or the op threw because it read an operand through a writable accessor.
/// </summary>
public static class CopyOnWriteOpSupport
{
    private static readonly ILookup<string, OpCase> ByMethod =
        OpParityRegistry.All().ToLookup(o => o.OpMethod, StringComparer.Ordinal);

    /// <summary>Op names with at least one overload that takes a tensor: those the probe must reach.</summary>
    private static readonly HashSet<string> TakesTensor = new HashSet<string>(
        typeof(IEngine).GetMethods()
            .Where(m => m.GetParameters().Any(p => IsTensorish(p.ParameterType) && !p.IsOut && !p.ParameterType.IsByRef))
            .Select(m => m.Name),
        StringComparer.Ordinal);

    private static bool IsTensorish(Type t)
    {
        if (t.IsArray) return IsTensorish(t.GetElementType() ?? typeof(object));
        if (!t.IsGenericType) return false;
        var def = t.GetGenericTypeDefinition();
        if (def == typeof(Tensor<>)) return true;
        return t.GetGenericArguments().Length == 1 && IsTensorish(t.GetGenericArguments()[0]);
    }

    /// <summary>Runs every registered case of the op through the probe.</summary>
    public static void RunByMethod(string opMethod)
    {
        var cases = ByMethod[opMethod].ToList();
        Skip.If(cases.Count == 0, $"NEEDS SPEC: IEngine.{opMethod} has no registry case to probe.");
        var failures = new List<string>();
        var outcomes = new List<Outcome>();
        foreach (var c in cases)
        {
            outcomes.Add(Run(c, e => c.RunFloat(e), failures));
            outcomes.Add(Run(c, e => c.RunDouble(e), failures));
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
        Skip.If(outcomes.All(o => o == Outcome.NotApplicable),
            $"The CPU engine rejects every case of IEngine.{opMethod} without the probe too, so none says anything about sharing.");
        bool reached = outcomes.Contains(Outcome.Reached);
        if (TakesTensor.Contains(opMethod))
        {
            Assert.True(reached,
                $"The probe never shared an argument of IEngine.{opMethod} with a clone: every case passed it only "
                + "views, strided, lazy or device tensors, which cannot share storage, so nothing was checked.");
        }
    }

    private enum Outcome { Reached, NotReached, NotApplicable }

    // Whether the op itself was called with a shared argument (failures go to the list).
    private static Outcome Run(OpCase c, Action<IEngine> run, List<string> failures)
    {
        var probe = new CopyOnWriteProbeEngine(new CpuEngine());
        try
        {
            run(probe);
        }
        catch (Exception ex) when (!IsCopyOnWriteFailure(ex))
        {
            // Not a copy-on-write finding unless the plain engine runs the case: an op that rejects the case on the
            // CPU says nothing about sharing.
            try { run(new CpuEngine()); }
            catch (Exception) { return Outcome.NotApplicable; }
            failures.Add($"{c.Name}: threw only through the probe: {ex.GetType().Name}: {ex.Message}");
        }
        catch (Exception ex)
        {
            failures.Add($"{c.Name}: {ex.Message}");
        }
        return probe.CheckedOps.Contains(c.OpMethod) ? Outcome.Reached : Outcome.NotReached;
    }

    private static bool IsCopyOnWriteFailure(Exception ex)
    {
        for (var e = ex; e is not null; e = e.InnerException)
        {
            if (e is TargetInvocationException) continue;
            if (e.Message.IndexOf("copy-on-write", StringComparison.OrdinalIgnoreCase) >= 0) return true;
        }
        return false;
    }
}
#endif
