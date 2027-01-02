using System.Diagnostics.CodeAnalysis;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// The parts of an inference trace that leave the plan's element type and come back to it: a cast from
/// <typeparamref name="T"/> to another element type, the ops recorded on that type, and the cast back (a float forward
/// computing one step in double, for instance). Each cast back to <typeparamref name="T"/> becomes one
/// <see cref="CompiledStep{T}"/> that replays, in trace order, every other-typed node it depends on and then itself,
/// so the plan stays homogeneous in <typeparamref name="T"/> and every replay computes exactly what the eager forward
/// computes.
/// </summary>
/// <remarks>
/// <para>
/// The step's inputs are every <typeparamref name="T"/> tensor its nodes read (the value the first cast converts, say)
/// plus the output of any earlier such step whose nodes it reads, so step reordering and memory planning order it
/// after its producers and keep what it reads alive until it has run.
/// </para>
/// <para>
/// A node of another element type whose value never returns to <typeparamref name="T"/> (an integer result the forward
/// returns or reads on the host) cannot be represented by a plan in <typeparamref name="T"/>, so the trace is still
/// refused with <see cref="GraphCaptureLimitation.MixedElementTypes"/>.
/// </para>
/// </remarks>
internal sealed class HeterogeneousInferenceRegions<T>
{
    internal const string StepName = "CrossElementTypeRegion";

    private readonly Dictionary<ILazyNode, CompiledStep<T>> _steps;

    private HeterogeneousInferenceRegions(Dictionary<ILazyNode, CompiledStep<T>> steps, ILazyNode[] foreignNodes)
    {
        _steps = steps;
        ForeignNodes = foreignNodes;
    }

    /// <summary>Every recorded node whose output is not of element type <typeparamref name="T"/>.</summary>
    internal ILazyNode[] ForeignNodes { get; }

    internal bool IsEmpty => ForeignNodes.Length == 0;

    /// <summary>The step that replaces <paramref name="node"/>, a cast back to <typeparamref name="T"/>.</summary>
    internal bool TryGetStep(ILazyNode node, [NotNullWhen(true)] out CompiledStep<T>? step)
        => _steps.TryGetValue(node, out step);

    internal static HeterogeneousInferenceRegions<T> Build(IReadOnlyList<ILazyNode> nodes)
    {
        var position = new Dictionary<ILazyNode, int>(nodes.Count);
        for (int i = 0; i < nodes.Count; i++) position[nodes[i]] = i;

        var owner = new Dictionary<ILazyNode, Tensor<T>>();
        var steps = new Dictionary<ILazyNode, CompiledStep<T>>();
        var foreign = new List<ILazyNode>();
        for (int i = 0; i < nodes.Count; i++)
        {
            var node = nodes[i];
            if (node is LazyNode<T>) continue;
            foreign.Add(node);
            if (node is not ICrossTypeNodeMetadata { OutputElementType: var outputType } || outputType != typeof(T))
                continue;
            if (node is not ISignableLazyNode { OutputTensor: Tensor<T> output })
                throw Refuse(node.OpName);

            var members = new List<ILazyNode>();
            var inputs = new List<Tensor<T>>();
            var seen = new HashSet<ILazyNode>();
            var pending = new Stack<ILazyNode>();
            pending.Push(node);
            while (pending.Count > 0)
            {
                var member = pending.Pop();
                if (!seen.Add(member)) continue;
                members.Add(member);
                if (member is ISignableLazyNode signable)
                {
                    for (int j = 0; j < signable.SignatureInputCount; j++)
                        if (signable.GetSignatureInput(j) is Tensor<T> typedInput) AddDistinct(inputs, typedInput);
                }
                foreach (var producer in member.GetInputNodes().Where(position.ContainsKey))
                {
                    // Producers outside the compiled nodes have already run; their outputs are plan constants.
                    if (producer is LazyNode<T> typedProducer) AddDistinct(inputs, typedProducer.Output);
                    else if (owner.TryGetValue(producer, out var earlier)) AddDistinct(inputs, earlier);
                    else pending.Push(producer);
                }
            }

            // If any T-typed in-place write scheduled before this cast-back node must run after a member of this
            // region (e.g. cast(x) -> x *= 2 -> cast(x) -> castBack), collapsing the region to one step at `node`
            // would move the earlier read after the write. Refuse so eager execution preserves read-before-write order.
            for (int k = 0; k < i; k++)
            {
                if (nodes[k] is LazyNode<T> { OrderPrerequisites: { Length: > 0 } prerequisites })
                {
                    for (int p = 0; p < prerequisites.Length; p++)
                    {
                        if (seen.Contains(prerequisites[p]))
                            throw new GraphCaptureNotSupportedException(
                                "Compile",
                                GraphCaptureLimitation.MixedElementTypes,
                                $"The captured inference graph mutates a {typeof(T).Name} tensor in place between a " +
                                $"cross-type read ({prerequisites[p].OpName}) and its conversion back ({node.OpName}), " +
                                "so a single cross-type step cannot preserve eager read-before-write order.");
                    }
                }
            }

            members.Sort((a, b) => position[a].CompareTo(position[b]));
            var actions = new Action<IEngine>[members.Count];
            for (int m = 0; m < members.Count; m++)
            {
                actions[m] = members[m] is ICompiledForwardNode forward
                    ? forward.CompileForwardAction()
                    : throw Refuse(members[m].OpName);
                owner[members[m]] = output;
            }

            steps[node] = new CompiledStep<T>(
                StepName,
                (engine, _) =>
                {
                    for (int a = 0; a < actions.Length; a++) actions[a](engine);
                },
                output,
                inputs.ToArray(),
                null,
                // Unique per region, so common-subexpression elimination never merges two regions reading one input.
                new object[] { members.ToArray() });
        }

        for (int i = 0; i < foreign.Count; i++)
        {
            if (!owner.ContainsKey(foreign[i]))
                throw new GraphCaptureNotSupportedException(
                    "Compile",
                    GraphCaptureLimitation.MixedElementTypes,
                    $"The captured inference graph computes {foreign[i].OpName} in another element type and never " +
                    $"converts that value back to {typeof(T).Name}, so a plan in {typeof(T).Name} cannot replay it. " +
                    "Cast the value back to the plan's element type inside the forward.");
        }

        return new HeterogeneousInferenceRegions<T>(steps, foreign.ToArray());
    }

    private static void AddDistinct(List<Tensor<T>> tensors, Tensor<T> tensor)
    {
        for (int i = 0; i < tensors.Count; i++)
            if (ReferenceEquals(tensors[i], tensor)) return;
        tensors.Add(tensor);
    }

    private static GraphCaptureNotSupportedException Refuse(string opName) =>
        new("Compile", GraphCaptureLimitation.MixedElementTypes,
            $"The captured inference graph crosses element types through {opName}, which has no compiled forward dispatch.");
}
