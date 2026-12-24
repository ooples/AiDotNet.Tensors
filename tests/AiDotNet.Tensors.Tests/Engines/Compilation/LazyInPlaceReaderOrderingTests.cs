using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// A lazy node reads each input as it was when the node was recorded, so an in-place write recorded later must run after
/// every earlier reader of its target, whichever is materialized first. Three kinds of reader were left unordered: an
/// in-place write of another tensor that reads the target (y += x before x *= 2), a reader of a view that shares the
/// target's storage, and a cross-type reader (an FFT). Each one read the written value when the write was materialized
/// first; the cross-type node also ran a later write early when it was materialized first.
/// </summary>
[Collection("CompilationGlobalState")]
public class LazyInPlaceReaderOrderingTests
{
    private static Tensor<float> Values(params float[] values) => new(values, new[] { values.Length });

    // The read and the in-place write use different tensor objects for the
    // same storage. The read must observe (x + 1) + 5x, not the initial x + 1.
    private static Tensor<float> ReadAfterWrite(CpuEngine engine, Tensor<float> input, string kind,
        out Tensor<float> observed)
    {
        var parent = engine.TensorAddScalar(input, 1f);
        observed = kind switch
        {
            "reshape" => parent.Reshape(4),
            "slice" => parent.Slice(0, 1, 2),
            "transpose" => parent.Transpose(new[] { 1, 0 }),
            "squeeze" => parent.Reshape(2, 1, 2).Squeeze(1),
            "sibling" => parent.Reshape(1, 4),
            "parent" => parent,
            _ => throw new ArgumentOutOfRangeException(nameof(kind))
        };
        var target = kind is "parent" or "sibling" ? parent.Reshape(4) : parent;
        Assert.True(target.SharesStorageWith(observed));
        var delta = engine.TensorMultiplyScalar(input, 5f);
        engine.TensorAddInPlace(target, target.Rank == 1 ? delta.Reshape(4) : delta);
        return engine.TensorAddScalar(observed, 4f);
    }

    [Theory]
    [InlineData("reshape")]
    [InlineData("slice")]
    [InlineData("transpose")]
    [InlineData("squeeze")]
    [InlineData("sibling")]
    [InlineData("parent")]
    public void Materializing_an_alias_reader_first_observes_the_write_exactly_once(string kind)
    {
        var engine = new CpuEngine();
        var x = Tensor<float>.CreateDefault(new[] { 2, 2 }, 1f);
        using (GraphMode.Enable())
        {
            var read = ReadAfterWrite(engine, x, kind, out var view);
            int count = kind == "slice" ? 2 : 4;
            Assert.Equal(Enumerable.Repeat(11f, count), read.ToArray());
            Assert.Equal(Enumerable.Repeat(7f, count), view.ToArray());
        }
    }

    [Fact]
    public void Host_read_of_a_leaf_observes_a_view_write_only_once_and_only_in_its_scope()
    {
        var engine = new CpuEngine();
        var input = Values(1, 2, 3, 4);
        var target = input.Reshape(2, 2);
        using (GraphMode.Enable())
        {
            engine.TensorMultiplyScalarInPlace(target, 3f);
            Assert.Equal(new[] { 3f, 6f, 9f, 12f }, input.ToArray());
            Assert.Equal(3f, input[0]);
            Assert.Equal(12f, target[1, 1]);
        }

        Assert.Equal(new[] { 3f, 6f, 9f, 12f }, input.ToArray());
        input.Fill(7f);
        Assert.Equal(new[] { 7f, 7f, 7f, 7f }, target.ToArray());
        using (GraphMode.Enable())
            Assert.Equal(7f, input[3]);
    }

    [Fact]
    public void Host_read_of_a_sibling_observes_ordered_writes_and_preserves_earlier_reads()
    {
        var engine = new CpuEngine();
        var input = Values(1, 2, 3, 4);
        using (GraphMode.Enable())
        {
            var parent = engine.TensorAddScalar(input, 1f);
            var sibling = parent.Reshape(2, 2);
            var target = parent.Reshape(1, 4);
            var before = engine.TensorMultiplyScalar(parent, 2f);
            engine.TensorMultiplyScalarInPlace(target, 3f);
            Assert.Equal(6f, sibling[0, 0]);
            Assert.Equal(new[] { 4f, 6f, 8f, 10f }, before.ToArray());
            engine.TensorMultiplyScalarInPlace(parent, 5f);
            Assert.Equal(new[] { 30f, 45f, 60f, 75f }, sibling.ToArray());
        }
    }

    [Fact]
    public void Host_data_read_of_an_input_changed_through_a_view_is_an_inference_escape()
    {
        var engine = new CpuEngine();
        var input = Values(1, 2, 3, 4);
        var target = input.Reshape(2, 2);
        using var scope = GraphMode.EnableInference();
        Assert.Equal(1f, input.DataVector.GetDataArray()[0]);
        Assert.Null(scope.HostEscape);
        engine.TensorMultiplyScalarInPlace(target, 3f);
        Assert.Equal(3f, input.DataVector.GetDataArray()[0]);
        Assert.NotNull(scope.HostEscape);
    }

    [Fact]
    public void Write_through_new_view_waits_for_reads_that_predate_the_view()
    {
        var engine = new CpuEngine();
        var input = Values(1, 2, 3, 4);
        using (GraphMode.Enable())
        {
            var before = engine.TensorMultiplyScalar(input, 3f);
            var target = input.Reshape(2, 2);
            engine.TensorMultiplyScalarInPlace(target, 5f);
            Assert.Equal(new[] { 5f, 10f, 15f, 20f }, target.ToArray());
            Assert.Equal(new[] { 3f, 6f, 9f, 12f }, before.ToArray());
        }
    }

    [Fact]
    public void Cross_type_reader_observes_the_prior_write_through_a_different_view()
    {
        var engine = new CpuEngine();
        var input = Values(1, 1, 1, 1);
        using (GraphMode.Enable())
        {
            var target = input.Reshape(2, 2);
            engine.TensorMultiplyScalarInPlace(target, 3f);
            var spectrum = engine.NativeComplexFFT(input);
            var magnitude = engine.NativeComplexMagnitude(spectrum);
            Assert.Equal(12f, magnitude[0], precision: 5);
        }
    }

    [Theory]
    [InlineData(false, "reshape")]
    [InlineData(true, "reshape")]
    [InlineData(false, "parent")]
    [InlineData(true, "sibling")]
    [InlineData(false, "slice")]
    [InlineData(true, "transpose")]
    public void Retained_alias_and_loss_gradient_observe_each_replayed_write(bool pool, string kind)
    {
        var engine = new CpuEngine();
        using var active = AiDotNetEngine.UseInCurrentContext(engine);
        using var options = TensorCodecOptions.Push(new TensorCodecOptions { EnableBackwardGradientPooling = pool });
        var input = Tensor<float>.CreateDefault(new[] { 2, 2 }, 1f);
        int count = kind == "slice" ? 2 : 4;
        var weight = Tensor<float>.CreateDefault(new[] { count }, 1f);
        Tensor<float> observed, read;
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.EnableTraining(new[] { weight }))
        {
            read = ReadAfterWrite(engine, input, kind, out observed);
            GradientRecording.RetainOutput(observed);
            GradientRecording.RetainOutput(read);
            var weighted = engine.TensorMultiply(read.Reshape(count), weight);
            var loss = engine.ReduceSum(weighted, null);
            plan = scope.CompileTraining(new[] { weight }, loss);
        }
        using (plan)
        {
            foreach (float x in new[] { 1f, 2f, -0.5f })
            {
                input.Fill(x);
                float expected = 6 * x + 5;
                Assert.Equal(count * expected, plan.Step()[0]);
                Assert.Equal(Enumerable.Repeat(expected - 4, count), observed.ToArray());
                Assert.Equal(Enumerable.Repeat(expected, count), read.ToArray());
                Assert.Equal(Enumerable.Repeat(expected, count), plan.Gradients[0].ToArray());
            }
        }
    }

    [Theory]
    [InlineData("reshape")]
    [InlineData("parent")]
    [InlineData("sibling")]
    [InlineData("slice")]
    [InlineData("squeeze")]
    [InlineData("transpose")]
    public void Inference_linearization_preserves_writes_through_aliases(string kind)
    {
        var engine = new CpuEngine();
        using var active = AiDotNetEngine.UseInCurrentContext(engine);
        var input = Tensor<float>.CreateDefault(new[] { 2, 2 }, 1f);
        using var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileInference(new[] { input },
            () => ReadAfterWrite(engine, input, kind, out _));

        foreach (float x in new[] { 1f, 2f, -0.5f })
        {
            input.Fill(x);
            plan.SetInputs(new[] { input });
            Assert.Equal(Enumerable.Repeat(6 * x + 5, kind == "slice" ? 2 : 4), plan.Execute().ToArray());
            Assert.All(input.ToArray(), v => Assert.Equal(x, v));
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void An_in_place_write_that_reads_the_target_runs_before_the_targets_later_write(bool writeReadFirst)
    {
        var engine = new CpuEngine();
        var x = Values(1f, 3f);
        var y = Values(0f, 0f);
        float[] xRead, yRead;
        using (GraphMode.Enable())
        {
            engine.TensorAddInPlace(y, x);              // y += x reads x = [1, 3]
            engine.TensorMultiplyScalarInPlace(x, 2f);  // then x *= 2
            if (writeReadFirst) { xRead = x.ToArray(); yRead = y.ToArray(); }
            else { yRead = y.ToArray(); xRead = x.ToArray(); }
        }
        Assert.Equal(new[] { 1f, 3f }, yRead);
        Assert.Equal(new[] { 2f, 6f }, xRead);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_reader_of_a_view_runs_before_a_later_write_of_the_viewed_tensor(bool writeReadFirst)
    {
        var engine = new CpuEngine();
        var x = Values(1f, 2f, 3f, 4f);
        float[] xRead, rRead;
        using (GraphMode.Enable())
        {
            var v = engine.Reshape(x, new[] { 2, 2 });     // a view: shares x's storage
            var r = engine.TensorMultiplyScalar(v, 1f);    // reads the view
            engine.TensorMultiplyScalarInPlace(x, 2f);     // then x *= 2
            if (writeReadFirst) { xRead = x.ToArray(); rRead = r.ToArray(); }
            else { rRead = r.ToArray(); xRead = x.ToArray(); }
        }
        Assert.Equal(new[] { 1f, 2f, 3f, 4f }, rRead);
        Assert.Equal(new[] { 2f, 4f, 6f, 8f }, xRead);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_cross_type_reader_runs_before_a_later_write_and_does_not_run_it_early(bool writeReadFirst)
    {
        var engine = new CpuEngine();
        var host = new[] { 0.5f, -1.25f, 2f, 0.75f, -0.3f, 1.1f, 0.2f, -0.9f };
        var expected = engine.NativeComplexMagnitude(engine.NativeComplexFFT(Values(host))).ToArray();
        // Before the write: x wraps `host` itself, so after x *= 2 the array holds the doubled values.
        var doubled = host.Select(v => 2f * v).ToArray();
        var x = Values(host);
        float[] xRead, magRead;
        using (GraphMode.Enable())
        {
            var spectrum = engine.NativeComplexFFT(x);           // a cross-type node reading x
            var magnitude = engine.NativeComplexMagnitude(spectrum);
            engine.TensorMultiplyScalarInPlace(x, 2f);          // then x *= 2
            if (writeReadFirst) { xRead = x.ToArray(); magRead = magnitude.ToArray(); }
            else { magRead = magnitude.ToArray(); xRead = x.ToArray(); }
        }
        Assert.Equal(doubled, xRead);
        Assert.Equal(expected.Length, magRead.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - magRead[i]) <= 1e-5f * Math.Max(1f, Math.Abs(expected[i])),
                $"|FFT(x)|[{i}] = {magRead[i]}, expected {expected[i]} (the FFT read x after the write)");
    }

    [Fact]
    public void A_nested_scopes_write_runs_after_the_enclosing_scopes_pending_reader()
    {
        // The inner scope realizes x *= 2 when it closes; the outer scope's reader of x was still pending and read the
        // written value, because the write only looked for readers among its own scope's nodes.
        var engine = new CpuEngine();
        var x = Values(1f, 3f);
        Tensor<float> r;
        using (GraphMode.Enable())
        {
            r = engine.TensorMultiplyScalar(x, 1f);           // reads x = [1, 3]
            using (GraphMode.Enable())
                engine.TensorMultiplyScalarInPlace(x, 2f);    // then x *= 2, realized as the inner scope closes
            Assert.Equal(new[] { 1f, 3f }, r.ToArray());
        }
        Assert.Equal(new[] { 2f, 6f }, x.ToArray());
    }

    [Fact]
    public void A_write_after_a_long_trace_orders_only_the_readers_since_the_targets_producer()
    {
        // The scan stops at the target's prior producer; a reader recorded before that producer is not an earlier reader
        // of this write (it read the producer's predecessor), and the readers after it still are.
        var engine = new CpuEngine();
        var x = Values(1f, 3f);
        Tensor<float> before, after;
        using (GraphMode.Enable())
        {
            before = engine.TensorMultiplyScalar(x, 1f);      // reads x = [1, 3]
            engine.TensorMultiplyScalarInPlace(x, 2f);        // x = [2, 6]
            for (int i = 0; i < 64; i++) engine.TensorAddScalar(Values(0f), 1f);
            after = engine.TensorMultiplyScalar(x, 1f);       // reads x = [2, 6]
            engine.TensorMultiplyScalarInPlace(x, 5f);        // x = [10, 30]
            Assert.Equal(new[] { 10f, 30f }, x.ToArray());
            Assert.Equal(new[] { 2f, 6f }, after.ToArray());
            Assert.Equal(new[] { 1f, 3f }, before.ToArray());
        }
    }

    [Fact]
    public void A_fusable_chain_realized_by_a_nested_write_is_not_recomputed_by_the_outer_scope()
    {
        // The inner bias *= 2 realizes the outer Add (its earlier reader) when the inner scope closes. The outer compile
        // then fused MatMul + Add + ReLU into a new, unrealized node, which recomputed from the doubled bias.
        var engine = new CpuEngine();
        var input = new Tensor<float>(new[] { 1f, 2f, 0.5f, 3f, 1f, 2f }, new[] { 2, 3 });
        var weights = new Tensor<float>(new[] { 0.5f, 1f, 1f, 0.25f, 2f, 0.5f }, new[] { 3, 2 });
        var hostBias = new[] { 1f, 2f };
        var expected = engine.ReLU(engine.TensorAdd(engine.TensorMatMul(input, weights), Values(hostBias))).ToArray();
        var bias = Values(hostBias);
        Tensor<float> result;
        using (GraphMode.Enable())
        {
            result = engine.ReLU(engine.TensorAdd(engine.TensorMatMul(input, weights), bias));
            using (GraphMode.Enable())
                engine.TensorMultiplyScalarInPlace(bias, 2f);
        }
        var actual = result.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5f * Math.Max(1f, Math.Abs(expected[i])),
                $"relu(x w + b)[{i}] = {actual[i]}, expected {expected[i]} (recomputed from the written bias)");
        Assert.Equal(new[] { 2f, 4f }, bias.ToArray());
    }

    [Fact]
    public void A_fusable_reader_of_a_later_written_tensor_still_reads_it_before_the_write()
    {
        // MatMul + bias Add + ReLU fuses into one linear node. The Add reads the bias before bias *= 2; the fused node
        // that replaced it was recorded at order 0, so it took the write as the bias's producer and ran after it, and the
        // write's ordering edge named the Add that fusion removed.
        var engine = new CpuEngine();
        var input = new Tensor<float>(new[] { 1f, 2f, 0.5f, 3f, 1f, 2f }, new[] { 2, 3 });
        var weights = new Tensor<float>(new[] { 0.5f, 1f, 1f, 0.25f, 2f, 0.5f }, new[] { 3, 2 });
        var hostBias = new[] { 1f, 2f };
        var expected = engine.ReLU(engine.TensorAdd(engine.TensorMatMul(input, weights), Values(hostBias))).ToArray();
        var bias = Values(hostBias);
        Tensor<float> result;
        using (var scope = GraphMode.Enable())
        {
            result = engine.ReLU(engine.TensorAdd(engine.TensorMatMul(input, weights), bias));
            engine.TensorMultiplyScalarInPlace(bias, 2f);
            scope.Realize();
        }
        var actual = result.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5f * Math.Max(1f, Math.Abs(expected[i])),
                $"relu(x w + b)[{i}] = {actual[i]}, expected {expected[i]} (the bias was read after the write)");
        Assert.Equal(new[] { 2f, 4f }, bias.ToArray());
    }
}
