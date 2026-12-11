// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Per-sample GradientTape GC churn: a CPU training loop that opens one short-lived tape per sample must not slow down
// over repeated fits.

#nullable disable

using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Diagnostics.Tracing;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

/// <summary>Timing and GC-count assertions read process-wide state, so nothing may run beside them.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public class PerSampleTapeGcChurnCollection
{
    public const string Name = "PerSampleTapeGcChurn";
}

[Collection(PerSampleTapeGcChurnCollection.Name)]
public class PerSampleTapeGcChurnTests
{
    private const int Fits = 15;
    // Large enough that, before the fix, each fit added ~84k dependent GC handles (28 per step) that only a gen-2
    // collection frees: median fit time went 281 -> 516 ms over 15 fits, GC pause per fit 40 -> 350 ms, with no gen-2.
    private const int SamplesPerFit = 3000;
    // The weak-table census needs fewer steps: it counts entries, not time.
    private const int CensusSteps = 300;
    private const int InputDim = 8, Hidden = 32;

    private readonly ITestOutputHelper _output;

    public PerSampleTapeGcChurnTests(ITestOutputHelper output)
    {
        _output = output;
        AiDotNetEngine.Current = new CpuEngine();
        AiDotNet.Tensors.Engines.Compilation.AutoTrainingCompiler.ResetState();
        AiDotNet.Tensors.Helpers.AutoTensorCache.Clear();
    }

    private sealed class Mlp
    {
        public Tensor<double> W1, B1, W2, B2, W3, B3;

        public Mlp(int seed)
        {
            var rng = new Random(seed);
            W1 = Rand(rng, InputDim, Hidden); B1 = Rand(rng, 1, Hidden);
            W2 = Rand(rng, Hidden, Hidden); B2 = Rand(rng, 1, Hidden);
            W3 = Rand(rng, Hidden, 1); B3 = Rand(rng, 1, 1);
        }

        public Tensor<double>[] Parameters => new[] { W1, B1, W2, B2, W3, B3 };
    }

    private static Tensor<double> Rand(Random rng, int rows, int cols)
    {
        var data = new double[rows * cols];
        for (int i = 0; i < data.Length; i++) data[i] = (rng.NextDouble() - 0.5) * 0.2;
        return new Tensor<double>(data, new[] { rows, cols });
    }

    // One fit: a fresh model trained sample by sample, each sample under its own short-lived tape.
    private static void Fit(CpuEngine engine, Tensor<double>[] xs, Tensor<double>[] ys, int seed)
    {
        var model = new Mlp(seed);
        var parameters = model.Parameters;
        for (int s = 0; s < xs.Length; s++)
        {
            Dictionary<Tensor<double>, Tensor<double>> grads;
            using (var tape = new GradientTape<double>())
            {
                var h1 = engine.ReLU(engine.TensorBroadcastAdd(engine.TensorMatMul(xs[s], model.W1), model.B1));
                var h2 = engine.Tanh(engine.TensorBroadcastAdd(engine.TensorMatMul(h1, model.W2), model.B2));
                var pred = engine.TensorBroadcastAdd(engine.TensorMatMul(h2, model.W3), model.B3);
                var diff = engine.TensorSubtract(pred, ys[s]);
                var loss = engine.ReduceMean(engine.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
                grads = tape.ComputeGradients(loss, parameters);
            }
            foreach (var p in parameters)
                if (grads.TryGetValue(p, out var g))
                    engine.TensorSubtractInPlace(p, engine.TensorMultiplyScalar(g, 0.01));
        }
    }

    private static (Tensor<double>[] Xs, Tensor<double>[] Ys) Data()
    {
        var rng = new Random(1234);
        var xs = new Tensor<double>[SamplesPerFit];
        var ys = new Tensor<double>[SamplesPerFit];
        for (int i = 0; i < SamplesPerFit; i++)
        {
            xs[i] = Rand(rng, 1, InputDim);
            ys[i] = Rand(rng, 1, 1);
        }
        return (xs, ys);
    }

    private static double Median(IEnumerable<double> values)
    {
        var sorted = values.OrderBy(v => v).ToArray();
        int n = sorted.Length;
        return n % 2 == 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
    }

#if NET
    // GC handles the runtime has allocated, from each collection's GCHeapStats event.
    private sealed class GcHandleListener : EventListener
    {
        private long _handles = -1;
        private long _events;

        public long Events => Interlocked.Read(ref _events);
        public long Handles => Interlocked.Read(ref _handles);

        protected override void OnEventSourceCreated(EventSource source)
        {
            if (source.Name == "Microsoft-Windows-DotNETRuntime")
                EnableEvents(source, EventLevel.Informational, (EventKeywords)0x1);   // GC keyword
        }

        protected override void OnEventWritten(EventWrittenEventArgs e)
        {
            if (e.EventName is null || !e.EventName.StartsWith("GCHeapStats", StringComparison.Ordinal) || e.PayloadNames is null)
                return;
            int index = e.PayloadNames.IndexOf("GCHandleCount");
            if (index < 0) return;
            Interlocked.Exchange(ref _handles, Convert.ToInt64(e.Payload![index]));
            Interlocked.Increment(ref _events);
        }

        // Handles in use after a forced gen-0 collection. Gen 0 cannot free what only a gen-2 collection frees.
        public long AfterGen0()
        {
            long seen = Events;
            GC.Collect(0, GCCollectionMode.Forced, blocking: true);
            var wait = Stopwatch.StartNew();
            while (Events == seen && wait.Elapsed < TimeSpan.FromSeconds(10)) Thread.Sleep(10);
            Assert.True(Events != seen, "The runtime's GC events did not arrive.");
            return Handles;
        }
    }

    // The symptom was wall-clock: 15 fits of 3000 per-sample tapes went from 281 to 516 ms per fit (median of the first
    // five vs the last five), the GC pause per fit from 40 to 350 ms, with no gen-2 collection. The cause it asserts on
    // is exact where wall clock is not (a loaded runner slows late fits for its own reasons): each step left 28
    // dependent GC handles that only a gen-2 collection frees, and every gen-0 collection scanned them all.
    [Fact]
    public void RepeatedPerSampleTapeFits_DoNotAccumulateGcHandles()
    {
        using var listener = new GcHandleListener();
        var engine = (CpuEngine)AiDotNetEngine.Current;
        var (xs, ys) = Data();
        Fit(engine, xs, ys, seed: 0);   // JIT and pool warm-up, not measured
        GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();

        var ms = new double[Fits];
        var handles = new long[Fits];
        for (int f = 0; f < Fits; f++)
        {
            int g2 = GC.CollectionCount(2);
            var pause = GC.GetTotalPauseDuration();
            var sw = Stopwatch.StartNew();
            Fit(engine, xs, ys, seed: f + 1);
            sw.Stop();
            ms[f] = sw.Elapsed.TotalMilliseconds;
            _output.WriteLine($"fit {f,2}: {ms[f],8:F1} ms  gen2 {GC.CollectionCount(2) - g2,3}  " +
                $"pause {(GC.GetTotalPauseDuration() - pause).TotalMilliseconds,8:F1} ms");
            handles[f] = listener.AfterGen0();
            _output.WriteLine($"        GC handles {handles[f]}");
        }

        double early = Median(ms.Take(5)), late = Median(ms.Skip(Fits - 5));
        _output.WriteLine($"median early {early:F1} ms, late {late:F1} ms, ratio {late / early:F2}");

        // Ten fits are 30,000 tape steps: they added ~840,000 handles before the fix. Allow one per ten steps for
        // whatever else the process does in the meantime.
        long growth = handles[Fits - 1] - handles[4];
        Assert.True(growth <= 10 * SamplesPerFit / 10,
            $"GC handles grew by {growth} over fits 5..15 ({string.Join(", ", handles)}): per-sample tape steps leave " +
            $"handles that only a gen-2 collection frees (median fit {early:F1} -> {late:F1} ms).");
    }

    // Every static ConditionalWeakTable in the library (generic owners closed over double): none may gain entries with
    // the number of CPU tape steps. Each entry is a dependent GC handle, and a long-lived table frees a dead entry's
    // handle only when its old container is finalized, at a gen-2 collection. (.NET Framework's table cannot be
    // enumerated.)
    [Fact]
    public void PerSampleTapeSteps_DoNotGrowStaticWeakTables()
    {
        var engine = (CpuEngine)AiDotNetEngine.Current;
        var (xs, ys) = Data();
        var model = new Mlp(7);
        for (int s = 0; s < CensusSteps; s++)   // warm-up: one-time registrations are not per step
        {
            using var tape = new GradientTape<double>();
            var loss = engine.ReduceSum(engine.TensorMatMul(xs[s], model.W1), null);
            tape.ComputeGradients(loss, new[] { model.W1 });
        }
        GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();
        var before = Census();
        var keepAlive = new List<object>();
        // Keep every step's tensors alive so a collection cannot hide per-step entries.
        for (int s = 0; s < CensusSteps; s++)
        {
            using var tape = new GradientTape<double>();
            var h1 = engine.ReLU(engine.TensorBroadcastAdd(engine.TensorMatMul(xs[s], model.W1), model.B1));
            var pred = engine.TensorBroadcastAdd(engine.TensorMatMul(h1, model.W2), model.B2);
            var diff = engine.TensorSubtract(engine.ReduceSum(pred, null), engine.ReduceSum(ys[s], null));
            var loss = engine.TensorMultiply(diff, diff);
            var grads = tape.ComputeGradients(loss, model.Parameters.Take(4).ToArray());
            keepAlive.Add(tape); keepAlive.Add(h1); keepAlive.Add(pred); keepAlive.Add(loss); keepAlive.Add(grads);
        }
        var after = Census();
        var grown = after.Where(kv => kv.Value - (before.TryGetValue(kv.Key, out var b) ? b : 0) >= CensusSteps / 2)
            .Select(kv => $"{kv.Key}: {(before.TryGetValue(kv.Key, out var b) ? b : 0)} -> {kv.Value}").ToArray();
        foreach (var kv in after.Where(kv => kv.Value > 0)) _output.WriteLine($"{kv.Key}: {kv.Value}");
        GC.KeepAlive(keepAlive);
        Assert.True(grown.Length == 0, "Weak tables grew per CPU tape step: " + string.Join("; ", grown));
    }

    private static Dictionary<string, int> Census()
    {
        var counts = new Dictionary<string, int>();
        var assembly = typeof(GradientTape<>).Assembly;
        Type[] types;
        try { types = assembly.GetTypes(); }
        catch (ReflectionTypeLoadException e) { types = e.Types.Where(t => t is not null).ToArray(); }
        foreach (var open in types)
        {
            Type type = open;
            if (open.IsGenericTypeDefinition)
            {
                if (open.GetGenericArguments().Length != 1) continue;
                try { type = open.MakeGenericType(typeof(double)); } catch (ArgumentException) { continue; }
            }
            foreach (var field in type.GetFields(BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic))
            {
                if (field.FieldType.IsGenericParameter || !field.FieldType.IsGenericType) continue;
                if (field.FieldType.GetGenericTypeDefinition() != typeof(ConditionalWeakTable<,>)) continue;
                object table;
                try { table = field.GetValue(null); } catch (TargetInvocationException) { continue; }
                if (table is not IEnumerable entries) continue;
                int n = 0;
                foreach (var _ in entries) n++;
                counts[$"{type.Name}.{field.Name}"] = n;
            }
        }
        return counts;
    }
#endif
}
