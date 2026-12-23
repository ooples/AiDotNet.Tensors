using System.Diagnostics;
using AiDotNet.Tensors.Engines.Optimization;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Phase 7.4: Profiling-guided optimization — measures actual execution time
/// per compiled step to identify bottlenecks for targeted optimization.
///
/// Usage:
///   var profiler = new ProfilingCompiler&lt;float&gt;();
///   profiler.ProfileInference(plan, warmupSteps: 10, measureSteps: 100);
///   var report = profiler.GetReport();
///   // report.Profiles shows per-plan timing data
/// </summary>
public sealed class ProfilingCompiler<T>
{
    private readonly List<StepProfile> _profiles = new();

    /// <summary>
    /// Profiles a compiled inference plan by measuring per-step execution time.
    /// </summary>
    public void ProfileInference(ICompiledPlan<T> plan, int warmupSteps = 10, int measureSteps = 50)
    {
        if (plan is null) throw new ArgumentNullException(nameof(plan));
        if (warmupSteps < 0) throw new ArgumentOutOfRangeException(nameof(warmupSteps));
        if (measureSteps <= 0) throw new ArgumentOutOfRangeException(nameof(measureSteps));

        // Warmup
        for (int i = 0; i < warmupSteps; i++)
            plan.Execute();

        // Measure total time for N executions
        long startTicks = Stopwatch.GetTimestamp();
        for (int i = 0; i < measureSteps; i++)
            plan.Execute();
        double elapsedMs = (Stopwatch.GetTimestamp() - startTicks) * 1000.0 / Stopwatch.Frequency;

        _profiles.Add(new StepProfile(
            "InferencePlan",
            plan.StepCount,
            elapsedMs / measureSteps));
    }

    /// <summary>
    /// Profiles a compiled training plan by measuring per-step execution time.
    /// </summary>
    public void ProfileTraining(ICompiledTrainingPlan<T> plan, int warmupSteps = 5, int measureSteps = 20)
    {
        if (plan is null) throw new ArgumentNullException(nameof(plan));
        if (warmupSteps < 0) throw new ArgumentOutOfRangeException(nameof(warmupSteps));
        if (measureSteps <= 0) throw new ArgumentOutOfRangeException(nameof(measureSteps));

        // Warmup
        for (int i = 0; i < warmupSteps; i++)
            plan.Step();

        // Measure total time for N steps
        long startTicks = Stopwatch.GetTimestamp();
        for (int i = 0; i < measureSteps; i++)
            plan.Step();
        double elapsedMs = (Stopwatch.GetTimestamp() - startTicks) * 1000.0 / Stopwatch.Frequency;

        double msPerStep = elapsedMs / measureSteps;
        double stepsPerSecond = 1000.0 / msPerStep;

        _profiles.Add(new StepProfile(
            "TrainingPlan",
            plan.ForwardStepCount + plan.BackwardStepCount,
            msPerStep,
            stepsPerSecond));
    }

    /// <summary>Gets the profiling report with bottleneck analysis.</summary>
    public ProfilingReport GetReport()
    {
        return new ProfilingReport(_profiles.ToArray());
    }

    /// <summary>Clears all profiling data.</summary>
    public void Clear() => _profiles.Clear();
}

/// <summary>Profiling data for a single compiled step or plan.</summary>
public sealed class StepProfile
{
    public string Name { get; }
    public int StepCount { get; }
    public double MillisecondsPerExecution { get; }
    public double StepsPerSecond { get; }

    internal StepProfile(string name, int stepCount, double msPerExecution, double stepsPerSecond = 0)
    {
        Name = name;
        StepCount = stepCount;
        MillisecondsPerExecution = msPerExecution;
        StepsPerSecond = stepsPerSecond > 0 ? stepsPerSecond : 1000.0 / msPerExecution;
    }
}

/// <summary>Profiling report with bottleneck identification.</summary>
public sealed class ProfilingReport
{
    public StepProfile[] Profiles { get; }

    internal ProfilingReport(StepProfile[] profiles)
    {
        Profiles = profiles;
    }

    /// <summary>Gets the slowest profile (biggest optimization target).</summary>
    public StepProfile? Slowest
    {
        get
        {
            if (Profiles.Length == 0) return null;
            var best = Profiles[0];
            for (int i = 1; i < Profiles.Length; i++)
            {
                if (Profiles[i].MillisecondsPerExecution > best.MillisecondsPerExecution)
                    best = Profiles[i];
            }
            return best;
        }
    }

    /// <summary>Gets the fastest profile (baseline comparison).</summary>
    public StepProfile? Fastest
    {
        get
        {
            if (Profiles.Length == 0) return null;
            var best = Profiles[0];
            for (int i = 1; i < Profiles.Length; i++)
            {
                if (Profiles[i].MillisecondsPerExecution < best.MillisecondsPerExecution)
                    best = Profiles[i];
            }
            return best;
        }
    }

    /// <summary>Formats a human-readable summary.</summary>
    public override string ToString()
    {
        if (Profiles.Length == 0) return "No profiles recorded.";

        var sorted = new StepProfile[Profiles.Length];
        Array.Copy(Profiles, sorted, Profiles.Length);
        Array.Sort(sorted, static (a, b) => b.MillisecondsPerExecution.CompareTo(a.MillisecondsPerExecution));

        var sb = new System.Text.StringBuilder(Profiles.Length * 72 + 32);
        sb.AppendLine("=== Profiling Report ===");
        for (int i = 0; i < sorted.Length; i++)
        {
            var p = sorted[i];
            sb.AppendLine($"  {p.Name}: {p.MillisecondsPerExecution:F3}ms/exec, " +
                $"{p.StepsPerSecond:F0} steps/sec, {p.StepCount} compiled steps");
        }
        return sb.ToString();
    }
}
