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

        var results = new List<(string Name, Tensor<float> Result, float[] Expected)>();
        using var arena = TensorArena.Create();
        for (int pass = 0; pass < 2; pass++)
        {
            // Pass 0 fills the arena's pools with every size these ops rent; pass 1 runs suspended against them.
            foreach (var method in methods)
            {
                var args = method.GetParameters()
                    .Select((p, i) => p.ParameterType == typeof(Tensor<float>) ? (object)Owned(8, 8, 0.003f * (i + 1)) : p.DefaultValue)
                    .ToArray();
                Tensor<float>? result;
                try
                {
                    if (pass == 0) result = (Tensor<float>?)method.Invoke(Engine, args);
                    else using (TensorArena.Suspend()) result = (Tensor<float>?)method.Invoke(Engine, args);
                }
                catch (TargetInvocationException)
                {
                    continue;   // shapes or argument defaults this op rejects
                }
                if (pass == 1 && result is not null && !result.IsSparse && result._storage is not null)
                    results.Add((method.Name, result, result.ToArray()));
            }
            if (pass == 0) arena.Reset();
        }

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
        // The arena stays on this thread; the suspended part resumes on a pool thread and disposes its scope there.
        var (kept, hiddenAfterAwait, leftOnContinuation) = RunSuspendedAcrossAnAwait(input).GetAwaiter().GetResult();

        Assert.True(hiddenAfterAwait, "the arena was usable after the await inside the suspension");
        Assert.Null(leftOnContinuation);
        Assert.False(ArenaIssued(kept));
        Assert.Same(arena, TensorArena.Current);
    }

    private static async Task<(Tensor<float> Kept, bool HiddenAfterAwait, TensorArena? LeftOnContinuation)> RunSuspendedAcrossAnAwait(
        Tensor<float> input)
    {
        Tensor<float> kept;
        bool hidden;
        using (TensorArena.Suspend())
        {
            await Task.Delay(1).ConfigureAwait(false);
            hidden = TensorArena.Current is null;
            kept = Engine.TensorRandomUniformRange(input._shape, -1f, 1f, 5);
        }
        // The scope was disposed on the continuation's pool thread, which never had an arena: disposing must not have
        // handed it the one this flow suspended.
        return (kept, hidden, TensorArena.Current);
    }

    [Fact]
    public void Disposing_a_suspension_on_another_thread_moves_no_arena_between_threads()
    {
        using var arena = TensorArena.Create();
        var suspension = TensorArena.Suspend();
        Assert.Null(TensorArena.Current);

        TensorArena? seenThere = arena;
        var other = new Thread(() => { suspension.Dispose(); seenThere = TensorArena.Current; });
        using (ExecutionContext.SuppressFlow())
            other.Start();
        other.Join();

        Assert.Null(seenThere);
        // The flow that suspended resumes using its arena once the scope it opened is gone.
        suspension.Dispose();
        Assert.Same(arena, TensorArena.Current);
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
