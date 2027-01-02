using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <inheritdoc/>
    public virtual Tensor<T> TensorConvolution<T>(Tensor<T> input, Tensor<T> weight, Tensor<T>? bias, int[] stride, int[] padding,
        int[] dilation, bool transposed = false, int[]? outputPadding = null, int groups = 1)
    {
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (weight == null) throw new ArgumentNullException(nameof(weight));
        int dims = input.Rank - 2;
        if (dims < 1 || dims > 3 || weight.Rank != input.Rank)
            throw new ArgumentException("input must be [batch, channels, 1-3 spatial axes] and weight of the same rank.", nameof(input));
        int[] Axis(int[]? v, string name, int fill)
        {
            if (v == null)
            {
                var arr = new int[dims];
                for (int a = 0; a < dims; a++) arr[a] = fill;
                return arr;
            }
            if (v.Length == 1)
            {
                var arr = new int[dims];
                int val = v[0];
                for (int a = 0; a < dims; a++) arr[a] = val;
                return arr;
            }
            if (v.Length != dims) throw new ArgumentException($"{name} needs 1 or {dims} entries.", name);
            return v;
        }
        var s = Axis(stride, nameof(stride), 1); var p = Axis(padding, nameof(padding), 0);
        var d = Axis(dilation, nameof(dilation), 1); var op = Axis(outputPadding, nameof(outputPadding), 0);
        for (int a = 0; a < dims; a++)
        {
            if (s[a] < 1) throw new ArgumentOutOfRangeException(nameof(stride), "stride must be at least 1.");
            if (d[a] < 1) throw new ArgumentOutOfRangeException(nameof(dilation), "dilation must be at least 1.");
            if (p[a] < 0) throw new ArgumentOutOfRangeException(nameof(padding), "padding must not be negative.");
            // As PyTorch: output padding only resolves the transposed output size, so it is below the stride or the
            // dilation, and a plain convolution takes none.
            if (op[a] < 0 || (transposed ? op[a] >= Math.Max(s[a], d[a]) : op[a] != 0))
                throw new ArgumentOutOfRangeException(nameof(outputPadding), transposed
                    ? "outputPadding must be non-negative and smaller than the stride or the dilation."
                    : "outputPadding applies only to a transposed convolution.");
        }
        if (groups < 1 || input._shape[1] % groups != 0 || weight._shape[0] % groups != 0)
            throw new ArgumentException("groups must divide the input channels and weight's first axis.", nameof(groups));
        var x = input;
        if (transposed)
        {
            // The input spread below is a host index map that reads the input's values eagerly, so a graph trace would
            // bake them into the plan as a constant. As the other index-map ops: a training trace records the whole op as
            // one replayed node
            // (an inference trace too: each replay re-runs the op on that replay's values).
            if (GraphMode.IsActive)
            {
                var (capturedInput, capturedWeight, capturedBias) = (input, weight, bias);
                if (TryRecordCompiledOp("TensorConvolution", new Tensor<T>?[] { capturedInput, capturedWeight, capturedBias },
                        e => e.TensorConvolution(capturedInput, capturedWeight, capturedBias, stride, padding, dilation, true, outputPadding, groups),
                        out var compiledNode, inInferenceTrace: true))
                    return compiledNode;
                GraphMode.ThrowIfActiveUnsupported(GraphCaptureLimitation.HostBoundary);
            }
            // A transposed convolution is a stride-1 convolution of the input spread out by the stride, padded by
            // d(k-1)-p on each side (plus the output padding on the far side), with the kernel flipped and its
            // channel axes swapped.
            Span<int> lead = stackalloc int[dims];
            Span<int> spread = stackalloc int[dims];
            int inPlane = 1, outPlane = 1;
            for (int a = 0; a < dims; a++)
            {
                int sp = input._shape[2 + a];
                int ka = weight._shape[2 + a];
                lead[a] = d[a] * (ka - 1) - p[a];
                spread[a] = (sp - 1) * s[a] + 1 + 2 * lead[a] + op[a];
                if (spread[a] < d[a] * (ka - 1) + 1) throw new ArgumentException("the transposed convolution's output would be empty.");
                inPlane *= sp;
                outPlane *= spread[a];
            }
            int planes = input._shape[0] * input._shape[1];
            var source = new int[planes * outPlane];
            Span<int> at = stackalloc int[dims];
            for (int q = 0; q < outPlane; q++)
            {
                int flat = 0, rest = q;
                bool hit = true;
                for (int a = dims - 1; a >= 0; a--) { at[a] = rest % spread[a]; rest /= spread[a]; }
                for (int a = 0; a < dims && hit; a++)
                {
                    int shifted = at[a] - lead[a];
                    int sp = input._shape[2 + a];
                    if (shifted < 0 || shifted % s[a] != 0 || shifted / s[a] >= sp) hit = false;
                    else flat = flat * sp + shifted / s[a];
                }
                for (int plane = 0; plane < planes; plane++) source[plane * outPlane + q] = hit ? plane * inPlane + flat : -1;
            }
            var spreadShape = new int[2 + dims];
            spreadShape[0] = input._shape[0];
            spreadShape[1] = input._shape[1];
            for (int a = 0; a < dims; a++) spreadShape[2 + a] = spread[a];
            x = IndexMap("TensorConvolution", input, spreadShape, source);
            // [in, out/g, k...] -> per group [out/g, in/g, k...] flipped, regrouped to [out, in/g, k...].
            int inPerGroup = weight._shape[0] / groups, outPerGroup = weight._shape[1];
            var wShape1 = new int[3 + dims];
            wShape1[0] = groups; wShape1[1] = inPerGroup; wShape1[2] = outPerGroup;
            var perm = new int[3 + dims];
            perm[0] = 0; perm[1] = 2; perm[2] = 1;
            var flipAxes = new int[dims];
            var wShape2 = new int[2 + dims];
            wShape2[0] = groups * outPerGroup; wShape2[1] = inPerGroup;
            for (int a = 0; a < dims; a++)
            {
                int ka = weight._shape[2 + a];
                wShape1[3 + a] = ka;
                perm[3 + a] = 3 + a;
                flipAxes[a] = 3 + a;
                wShape2[2 + a] = ka;
            }
            var w = Reshape(weight, wShape1);
            w = TensorPermute(w, perm);
            w = TensorFlip(w, flipAxes);
            weight = Reshape(w, wShape2);
            s = new int[dims];
            for (int a = 0; a < dims; a++) s[a] = 1;
            p = new int[dims];
        }
        int inGroup = x._shape[1] / groups, outGroup = weight._shape[0] / groups;
        if (weight._shape[1] != inGroup) throw new ArgumentException($"weight expects {weight._shape[1]} channels per group, input has {inGroup}.", nameof(weight));
        Tensor<T> y;
        if (groups == 1)
        {
            y = ConvolveSpatial(x, weight, s, p, d);
        }
        else
        {
            var outputs = new Tensor<T>[groups];
            for (int g = 0; g < groups; g++)
            {
                var xg = TensorNarrow(x, 1, g * inGroup, inGroup);
                var wg = TensorNarrow(weight, 0, g * outGroup, outGroup);
                outputs[g] = ConvolveSpatial(xg, wg, s, p, d);
            }
            y = TensorConcatenate(outputs, 1);
        }
        if (bias == null) return y;
        if (bias.Length != y._shape[1])
            throw new ArgumentException($"bias has {bias.Length} entries; the convolution has {y._shape[1]} output channels.", nameof(bias));
        var biasShape = new int[2 + dims];
        biasShape[0] = 1;
        biasShape[1] = bias.Length;
        for (int a = 0; a < dims; a++) biasShape[2 + a] = 1;
        return TensorAdd(y, TensorBroadcastTo(Reshape(bias, biasShape), (int[])y._shape.Clone()));
    }

    // 1-D runs as 2-D over a unit height, so every rank gets per-axis stride, padding and dilation.
    private Tensor<T> ConvolveSpatial<T>(Tensor<T> x, Tensor<T> w, int[] s, int[] p, int[] d)
    {
        switch (s.Length)
        {
            case 1:
                var y = Conv2D(Reshape(x, new[] { x._shape[0], x._shape[1], 1, x._shape[2] }),
                    Reshape(w, new[] { w._shape[0], w._shape[1], 1, w._shape[2] }),
                    new[] { 1, s[0] }, new[] { 0, p[0] }, new[] { 1, d[0] });
                return Reshape(y, new[] { y._shape[0], y._shape[1], y._shape[3] });
            case 2: return Conv2D(x, w, s, p, d);
            default:
                // The array overload is not virtual, so it always ran on the host. A uniform geometry takes the virtual
                // scalar overload, which a device engine runs on its Conv3D kernel; a per-axis one stays on the host and
                // is recorded as a fallback (native kernel tracked in https://github.com/ooples/AiDotNet.Tensors/issues/1112).
                if (s[0] == s[1] && s[1] == s[2] && p[0] == p[1] && p[1] == p[2] && d[0] == d[1] && d[1] == d[2])
                    return Conv3D(x, w, s[0], p[0], d[0]);
                if (SupportsGpu) AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe.OnFallback("TensorConvolution: per-axis 3-D geometry has no device kernel", null);
                return Conv3D(x, w, s, p, d);
        }
    }
}
