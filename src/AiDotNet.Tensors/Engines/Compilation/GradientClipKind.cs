namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>How a compiled training plan clips each gradient on its own (<see cref="ICompiledTrainingPlanGradientClip"/>).</summary>
public enum GradientClipKind
{
    /// <summary>No clipping of single gradients or elements.</summary>
    None = 0,

    /// <summary>
    /// Scales every parameter's gradient by <c>limit / max(norm, limit)</c>, its own L2 norm: TensorFlow's
    /// <c>tf.clip_by_norm</c>, which Keras optimizers apply as <c>clipnorm</c>.
    /// </summary>
    NormPerTensor = 1,

    /// <summary>
    /// Limits every gradient element to <c>[-limit, limit]</c>: PyTorch's <c>clip_grad_value_</c>, Keras's
    /// <c>clipvalue</c> and MXNet's <c>clip_gradient</c>.
    /// </summary>
    Value = 2,
}

/// <summary>
/// Clips each gradient of a compiled training plan on its own, beside the global-norm clip of
/// <see cref="ICompiledTrainingPlan{T}.SetMaxGradNorm"/>.
/// </summary>
/// <remarks>
/// Separate from <see cref="ICompiledTrainingPlan{T}"/> so adding it breaks no existing implementer of that interface
/// (default interface members are unavailable on .NET Framework). The built-in plan implements both; test for it with
/// <c>plan is ICompiledTrainingPlanGradientClip clip</c>.
/// </remarks>
public interface ICompiledTrainingPlanGradientClip
{
    /// <summary>
    /// Sets the clip that runs each step after the global-norm clip and before the optimizer update, on the same side of
    /// the L2 term. Replaces any earlier call.
    /// </summary>
    /// <param name="kind">What is clipped; <see cref="GradientClipKind.None"/> switches it off.</param>
    /// <param name="limit">
    /// The largest norm or element: positive and finite. Ignored for <see cref="GradientClipKind.None"/>.
    /// </param>
    /// <remarks>
    /// A NaN or infinite element stays as it is, so the step's finiteness check still sees it and skips the update.
    /// <see cref="INonFiniteGradientPolicyTarget"/> applies to the global-norm clip only.
    /// </remarks>
    void SetGradientClip(GradientClipKind kind, double limit);
}
