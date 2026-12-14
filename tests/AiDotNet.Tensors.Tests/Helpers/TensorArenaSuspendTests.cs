using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Helpers;

/// <summary>
/// <see cref="TensorArena.Suspend"/> must give every result made inside it storage no arena can reissue: model state built
/// there (AiDotNet's MTGNN node embeddings, graph adjacencies, mel bases) outlives the caller's arena. Each test builds
/// inside an active arena, runs the op suspended, then resets the arena and has it reissue every buffer it holds,
/// overwritten, before reading the result back.
/// </summary>
[Collection(nameof(TensorArenaPinnedTests))]
public sealed class TensorArenaSuspendTests
{
    private static readonly CpuEngine Engine = new();

    private static bool ArenaIssued<T>(Tensor<T> tensor)
        => tensor.GetBackingArrayForCacheLookupUnsafe() is { } array && TensorArena.IsArenaIssued(array);

    private static Tensor<float> Owned(int rows, int cols, float scale = 0.01f)
    {
        var tensor = new Tensor<float>(new[] { rows, cols });
        for (int i = 0; i < tensor.Length; i++) tensor.SetFlat(i, 0.1f + scale * ((i * 7) % 101));
        return tensor;
    }

    // Rents every size the arena may hold again and overwrites it, as the next training step's ops would.
    private static void Clobber(TensorArena arena, IEnumerable<int> lengths)
    {
        arena.Reset();
        foreach (int length in lengths.Distinct())
            for (int i = 0; i < 4; i++)
            {
                TensorAllocator.RentUninitialized<float>(new[] { length }).AsWritableSpan().Fill(-12345f);
                TensorAllocator.Rent<float>(new[] { length }).AsWritableSpan().Fill(-12345f);
            }
    }

    // Warms the arena with the given sizes, so its pools hold buffers the suspended op could have been handed.
    private static void Warm(IEnumerable<int> lengths)
    {
        foreach (int length in lengths.Distinct())
        {
            Engine.TensorRandomUniformRange(new[] { length }, -1f, 1f, 3);
            TensorAllocator.RentUninitialized<float>(new[] { length });
        }
    }

    public static IEnumerable<object[]> AuditedOps()
    {
        // The op families AiDotNet's arena-residency audit (#2868) found holding model state in arena memory.
        yield return new object[] { "TensorRandomUniformRange", (Func<Tensor<float>, Tensor<float>>)(x => Engine.TensorRandomUniformRange(x._shape, -0.5f, 0.5f, 11)) };
        yield return new object[] { "TensorMap", (Func<Tensor<float>, Tensor<float>>)(x => Engine.TensorMap(x, v => v * 3f + 1f)) };
        yield return new object[] { "TensorNormalize", (Func<Tensor<float>, Tensor<float>>)(x => Engine.TensorNormalize(x, 1, 1e-5f)) };
        yield return new object[] { "TensorTranspose", (Func<Tensor<float>, Tensor<float>>)(x => Engine.TensorTranspose(x)) };
        yield return new object[] { "TensorMatMul", (Func<Tensor<float>, Tensor<float>>)(x => Engine.TensorMatMul(x, Engine.TensorTranspose(x))) };
        yield return new object[] { "TensorSoftmax", (Func<Tensor<float>, Tensor<float>>)(x => Engine.TensorSoftmax(Engine.TensorReLU(x), 1)) };
        yield return new object[] { "TensorSubtract", (Func<Tensor<float>, Tensor<float>>)(x => Engine.TensorSubtract(x, Engine.TensorMultiplyScalar(x, 0.5f))) };
        yield return new object[] { "Reshape", (Func<Tensor<float>, Tensor<float>>)(x => Engine.Reshape(Engine.TensorAddScalar(x, 1f), new[] { x.Length })) };
    }

    [Theory]
    [MemberData(nameof(AuditedOps))]
    public void Audited_op_family_result_survives_the_arena_being_reset_and_reused(string name, Func<Tensor<float>, Tensor<float>> op)
    {
        const int rows = 207, cols = 40;   // MTGNN's 207-node embedding, 8280 elements
        var input = Owned(rows, cols);
        using var arena = TensorArena.Create();
        var lengths = new[] { rows * cols, rows * rows, rows, cols };
        Warm(lengths);

        Tensor<float> kept;
        using (TensorArena.Suspend())
            kept = op(input);
        var expected = kept.ToArray();

        Assert.False(ArenaIssued(kept), $"{name} returned arena storage under Suspend");
        Clobber(arena, lengths.Concat(new[] { kept.Length }));
        Assert.Equal(expected, kept.ToArray());
    }

    [Fact]
    public void Every_engine_op_returns_owned_storage_under_Suspend()
    {
        // Every IEngine method generic in T that returns a tensor and takes only tensors (others defaulted), run on
        // owned inputs. A result that is a view of its input shares the input's storage by contract, so inputs here are
        // owned and any arena storage in a result came from a rent.
        var methods = typeof(IEngine).GetMethods()
            .Where(m => m.IsGenericMethodDefinition && m.GetGenericArguments().Length == 1
                && m.ReturnType.IsGenericType && m.ReturnType.GetGenericTypeDefinition() == typeof(Tensor<>))
            .Select(m => m.MakeGenericMethod(typeof(float)))
            .Where(m => m.ReturnType == typeof(Tensor<float>))
            .Where(m => m.GetParameters() is { Length: > 0 } ps
                && ps.All(p => p.ParameterType == typeof(Tensor<float>) || p.IsOptional))
            .ToList();
        object?[] ArgsFor(MethodInfo method) => method.GetParameters()
            .Select((p, i) => p.ParameterType == typeof(Tensor<float>) ? (object)Owned(8, 8, 0.003f * (i + 1)) : p.DefaultValue)
            .ToArray();

        using var arena = TensorArena.Create();
        // Unsuspended, the ops fill the arena's pools with every size they rent, and show which ops accept these
        // arguments at all. Only those are swept; each must then also run, and be checked, suspended.
        var supported = new List<MethodInfo>();
        foreach (var method in methods)
        {
            Tensor<float>? result;
            try { result = (Tensor<float>?)method.Invoke(Engine, ArgsFor(method)); }
            catch (TargetInvocationException) { continue; }   // shapes or argument defaults this op rejects
            if (result is not null && !result.IsSparse && result._storage is not null) supported.Add(method);
        }
        arena.Reset();

        var results = new List<(string Name, Tensor<float> Result, float[] Expected)>();
        var failed = new List<string>();
        foreach (var method in supported)
        {
            try
            {
                Tensor<float>? result;
                using (TensorArena.Suspend()) result = (Tensor<float>?)method.Invoke(Engine, ArgsFor(method));
                if (result is null) { failed.Add(method.Name + " returned null"); continue; }
                results.Add((method.Name, result, result.ToArray()));
            }
            catch (TargetInvocationException e)
            {
                failed.Add($"{method.Name} threw {e.InnerException?.GetType().Name}");
            }
        }

        Assert.True(failed.Count == 0, "ops that ran unsuspended failed under Suspend: " + string.Join(", ", failed));
        Assert.True(results.Count > 200, $"only {results.Count} engine ops ran; the sweep no longer covers the op surface");
        var issued = results.Where(r => ArenaIssued(r.Result)).Select(r => r.Name).ToList();
        Assert.True(issued.Count == 0, "arena storage under Suspend: " + string.Join(", ", issued));

        Clobber(arena, results.Select(r => r.Result.Length));
        var changed = results.Where(r => !r.Expected.SequenceEqual(r.Result.ToArray())).Select(r => r.Name).ToList();
        Assert.True(changed.Count == 0, "overwritten after the arena was reused: " + string.Join(", ", changed));
    }

    [Fact]
    public void Inference_plan_compiled_inside_an_arena_owns_its_buffers()
    {
        var input = Owned(4, 300);
        using var cache = new CompiledModelCache<float>();
        using var arena = TensorArena.Create();
        Func<Tensor<float>, Tensor<float>> forward = t => Engine.TensorMultiplyScalar(Engine.Tanh(t), 2f);
        var expected = forward(input).ToArray();

        var plan = cache.GetOrCompileInference(input, forward);
        var first = plan.Execute();
        Assert.False(ArenaIssued(first), "a cached plan's output buffer was rented from the caller's arena");

        // The next step: the arena reissues everything it holds, then the cached plan replays.
        Clobber(arena, new[] { input.Length });
        Assert.Equal(expected, first.ToArray());
        using (TensorArena.Suspend())
        {
            var replay = cache.GetOrCompileInference(input, forward).Execute();
            Assert.False(ArenaIssued(replay));
            Assert.Equal(expected, replay.ToArray());
        }
    }

    [Fact]
    public void Inference_plan_whose_forward_opens_its_own_arena_owns_its_buffers()
    {
        var input = Owned(4, 300);
        using var cache = new CompiledModelCache<float>();
        Func<Tensor<float>, Tensor<float>> plain = t => Engine.TensorMultiplyScalar(Engine.Tanh(t), 2f);
        var expected = plain(input).ToArray();
        TensorArena? opened = null;
        Func<Tensor<float>, Tensor<float>> forward = t =>
        {
            // A layer that brackets its forward in an arena of its own: the arena is gone when the trace compiles.
            using var own = TensorArena.Create();
            opened = own;
            Assert.Null(TensorArena.Current);
            var hidden = TensorAllocator.Rent<float>(new[] { 16 });
            Assert.False(ArenaIssued(hidden), "a plan trace rented from an arena its own callback opened");
            return plain(t);
        };

        using var arena = TensorArena.Create();
        var output = cache.GetOrCompileInference(input, forward).Execute();
        Assert.NotNull(opened);
        Assert.False(ArenaIssued(output));
        Clobber(arena, new[] { input.Length, 16 });
        Assert.Equal(expected, output.ToArray());
    }

    [Fact]
    public void Suspension_holds_in_work_run_on_a_thread_with_its_own_arena()
    {
        // A parallel work item or an await continuation runs in the starting flow's ExecutionContext on a pool thread,
        // which may have its own arena active (a worker that inlines another flow's item while inside its arena).
        var input = Owned(64, 64);
        Tensor<float>? result = null;
        float[]? expected = null, afterReuse = null;
        bool otherArenaHidden = false, workerArenaRestored = false;
        Exception? failure = null;

        using (TensorArena.Suspend())
        {
            var captured = ExecutionContext.Capture()!;
            var worker = new Thread(() =>
            {
                try
                {
                    using var workerArena = TensorArena.Create();
                    Warm(new[] { input.Length });
                    workerArena.Reset();
                    ExecutionContext.Run(captured, _ =>
                    {
                        otherArenaHidden = TensorArena.Current is null;
                        result = Engine.TensorMap(input, v => v + 2f);
                        expected = result.ToArray();
                    }, null);
                    workerArenaRestored = ReferenceEquals(workerArena, TensorArena.Current);
                    Clobber(workerArena, new[] { input.Length });
                    afterReuse = result!.ToArray();
                }
                catch (Exception e) { failure = e; }
            });
            // The worker is a thread of its own flow, as a pool thread is, so it does not inherit the suspension.
            using (ExecutionContext.SuppressFlow())
                worker.Start();
            worker.Join();
        }

        Assert.Null(failure);
        Assert.True(otherArenaHidden, "the worker's arena was visible to the suspended flow");
        Assert.True(workerArenaRestored, "the worker lost its own arena after running the suspended work");
        Assert.False(ArenaIssued(result!));
        Assert.Equal(expected, afterReuse);
    }

    [Fact]
    public void Work_started_after_the_suspension_ended_uses_the_arena_again()
    {
        using var arena = TensorArena.Create();
        ExecutionContext captured;
        using (TensorArena.Suspend())
            captured = ExecutionContext.Capture()!;
        TensorArena? seen = null;
        ExecutionContext.Run(captured, _ => seen = TensorArena.Current, null);
        Assert.Same(arena, seen);
    }

    [Fact]
    public void Suspension_holds_across_an_await_and_leaves_no_arena_on_the_continuation_thread()
    {
        var input = Owned(64, 64);
        using var arena = TensorArena.Create();
        int testThread = Environment.CurrentManagedThreadId;
        // The arena stays on this thread. The suspended part awaits a task that is still incomplete when it gets there,
        // and that another thread completes, so it resumes on a pool thread and disposes its scope there.
        var gate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var run = RunSuspendedAcrossAnAwait(input, gate.Task);
        Assert.False(run.IsCompleted);
        var completer = new Thread(() => gate.SetResult(true));
        using (ExecutionContext.SuppressFlow())
            completer.Start();
        var (kept, hiddenAfterAwait, leftOnContinuation, continuationThread) = run.GetAwaiter().GetResult();
        completer.Join();

        Assert.NotEqual(testThread, continuationThread);
        Assert.True(hiddenAfterAwait, "the arena was usable after the await inside the suspension");
        Assert.Null(leftOnContinuation);
        Assert.False(ArenaIssued(kept));
        Assert.Same(arena, TensorArena.Current);
    }

    private static async Task<(Tensor<float> Kept, bool HiddenAfterAwait, TensorArena? LeftOnContinuation, int Thread)>
        RunSuspendedAcrossAnAwait(Tensor<float> input, Task gate)
    {
        Tensor<float> kept;
        bool hidden;
        using (TensorArena.Suspend())
        {
            await gate.ConfigureAwait(false);
            hidden = TensorArena.Current is null;
            kept = Engine.TensorRandomUniformRange(input._shape, -1f, 1f, 5);
        }
        // The scope was disposed on the continuation's pool thread, which never had an arena: disposing must not have
        // handed it the one this flow suspended.
        return (kept, hidden, TensorArena.Current, Environment.CurrentManagedThreadId);
    }

    [Fact]
    public void Disposing_a_suspension_on_another_thread_moves_no_arena_between_threads()
    {
        using var arena = TensorArena.Create();
        var suspension = TensorArena.Suspend();
        try
        {
            Assert.Null(TensorArena.Current);

            TensorArena? seenThere = arena;
            var other = new Thread(() => { suspension.Dispose(); seenThere = TensorArena.Current; });
            using (ExecutionContext.SuppressFlow())
                other.Start();
            other.Join();

            Assert.Null(seenThere);
            // The scope is over wherever it was disposed: the flow that opened it uses its arena again at once.
            Assert.Same(arena, TensorArena.Current);
        }
        finally
        {
            suspension.Dispose();
        }
        Assert.Same(arena, TensorArena.Current);
    }

    [Fact]
    public void Suspensions_disposed_by_another_flow_do_not_accumulate_on_the_origin_flow()
    {
        for (int i = 0; i < 50; i++)
        {
            var suspension = TensorArena.Suspend();
            var other = new Thread(suspension.Dispose);
            using (ExecutionContext.SuppressFlow())
                other.Start();
            other.Join();
        }
        using var next = (TensorArena.SuspendScope)TensorArena.Suspend();
        Assert.Null(next.Outer);
    }

    [Fact]
    public void Disposing_a_nested_arena_skips_an_outer_arena_already_disposed()
    {
        using var root = TensorArena.Create();
        var outer = TensorArena.Create();
        var inner = TensorArena.Create();
        outer.Dispose();   // out of order: inner is still current
        Assert.Same(inner, TensorArena.Current);
        inner.Dispose();
        Assert.Same(root, TensorArena.Current);
    }

    [Fact]
    public void Ending_an_activation_skips_an_arena_disposed_meanwhile()
    {
        using var root = TensorArena.Create();
        var outer = TensorArena.Create();
        using var detached = TensorArena.CreateDetached();
        var activation = detached.Activate();
        outer.Dispose();   // not current, so it changes nothing yet
        activation.Dispose();
        Assert.Same(root, TensorArena.Current);
    }

    [Fact]
    public void Disposing_an_active_detached_arena_restores_what_its_activation_saved()
    {
        using var root = TensorArena.Create();
        var detached = TensorArena.CreateDetached();
        var activation = detached.Activate();
        detached.Dispose();
        Assert.Same(root, TensorArena.Current);
        activation.Dispose();   // its arena is no longer current: changes nothing
        Assert.Same(root, TensorArena.Current);
    }

    [Fact]
    public void Disposing_a_nested_arena_skips_a_disposed_detached_arena_to_what_its_activation_saved()
    {
        using var root = TensorArena.Create();
        var detached = TensorArena.CreateDetached();
        var activation = detached.Activate();
        var nested = TensorArena.Create();
        detached.Dispose();   // out of order: nested is still current
        Assert.Same(nested, TensorArena.Current);
        nested.Dispose();
        Assert.Same(root, TensorArena.Current);
        activation.Dispose();
        Assert.Same(root, TensorArena.Current);
    }

    [Fact]
    public void Ending_an_activation_skips_a_disposed_detached_arena_it_saved()
    {
        using var root = TensorArena.Create();
        var first = TensorArena.CreateDetached();
        var firstActivation = first.Activate();
        using var second = TensorArena.CreateDetached();
        var secondActivation = second.Activate();
        first.Dispose();   // not current, so it changes nothing yet
        secondActivation.Dispose();
        Assert.Same(root, TensorArena.Current);
        firstActivation.Dispose();
        Assert.Same(root, TensorArena.Current);
    }

    // A scenario that once looped forever runs on its own thread, so a regression fails the test instead of hanging it.
    private static void RunWithin(TimeSpan limit, Action scenario)
    {
        System.Runtime.ExceptionServices.ExceptionDispatchInfo? failure = null;
        var thread = new Thread(() =>
        {
            try { scenario(); }
            catch (Exception ex) { failure = System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex); }
        }) { IsBackground = true };
        thread.Start();
        Assert.True(thread.Join(limit), "disposing the arena never returned");
        failure?.Throw();
    }

    [Fact]
    public void Disposing_a_detached_arena_activated_inside_itself_restores_the_arena_its_outer_activation_saved()
    {
        RunWithin(TimeSpan.FromSeconds(30), () =>
        {
            using var root = TensorArena.Create();
            var detached = TensorArena.CreateDetached();
            var outer = detached.Activate();
            var inner = detached.Activate();   // saves the arena itself
            detached.Dispose();
            Assert.Same(root, TensorArena.Current);
            inner.Dispose();
            outer.Dispose();
            Assert.Same(root, TensorArena.Current);
        });
    }

    [Fact]
    public void Disposing_detached_arenas_that_activated_each_other_restores_the_nearest_live_saved_arena()
    {
        RunWithin(TimeSpan.FromSeconds(30), () =>
        {
            using var root = TensorArena.Create();
            var a = TensorArena.CreateDetached();
            var b = TensorArena.CreateDetached();
            var aOuter = a.Activate();
            var bScope = b.Activate();
            var aInner = a.Activate();   // a saved root, then b; b saved a
            a.Dispose();
            Assert.Same(b, TensorArena.Current);
            b.Dispose();                 // b's saved a is disposed, and a leads back to b: root
            Assert.Same(root, TensorArena.Current);
            aInner.Dispose();
            bScope.Dispose();
            aOuter.Dispose();
            Assert.Same(root, TensorArena.Current);
        });
    }

    [Fact]
    public void Ending_a_repeated_activation_restores_the_arena_itself_then_what_the_outer_one_saved()
    {
        using var root = TensorArena.Create();
        using var detached = TensorArena.CreateDetached();
        var outer = detached.Activate();
        var inner = detached.Activate();
        inner.Dispose();
        Assert.Same(detached, TensorArena.Current);
        outer.Dispose();
        Assert.Same(root, TensorArena.Current);
    }

    [Fact]
    public void An_arena_created_inside_a_suspension_is_used_and_the_outer_one_returns_after_both()
    {
        using var outer = TensorArena.Create();
        using (TensorArena.Suspend())
        {
            using (var inner = TensorArena.Create())
            {
                Assert.Same(inner, TensorArena.Current);
                Assert.True(ArenaIssued(TensorAllocator.Rent<float>(new[] { 32 })));
            }
            Assert.Null(TensorArena.Current);
            Assert.False(ArenaIssued(TensorAllocator.Rent<float>(new[] { 32 })));

            // Re-activating the suspended arena inside the scope makes it usable there, until that activation ends.
            using (outer.Activate())
                Assert.Same(outer, TensorArena.Current);
            Assert.Null(TensorArena.Current);
        }
        Assert.Same(outer, TensorArena.Current);
    }

    [Fact]
    public void Nested_suspensions_unwind_in_order()
    {
        using var arena = TensorArena.Create();
        var first = TensorArena.Suspend();
        var second = TensorArena.Suspend();
        second.Dispose();
        Assert.Null(TensorArena.Current);
        first.Dispose();
        Assert.Same(arena, TensorArena.Current);
        first.Dispose();   // idempotent
        Assert.Same(arena, TensorArena.Current);
    }
}
