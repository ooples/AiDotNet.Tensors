namespace AiDotNet.Tensors.Engines.Compilation.Serialization;

/// <summary>
/// Wire-format constants for the compiled-plan binary serialization format.
/// All multi-byte values are little-endian. The format is deterministic —
/// serialize → deserialize → serialize produces byte-identical output.
/// </summary>
internal static class PlanFormatConstants
{
    /// <summary>Magic bytes: "ATNS" (AiDotNet Tensors Serialized), LE uint32.</summary>
    internal const uint Magic = 0x534E5441; // 'A','T','N','S' in LE

    /// <summary>
    /// Format version. Bumped on breaking layout changes. The reader rejects
    /// files with a higher version (forward-incompat) and files with version 0
    /// (corruption). Files with the same version are guaranteed readable.
    /// </summary>
    /// <remarks>
    /// Version 2 added an explicit final-output tensor ID (written after the
    /// op sequence, before the footer) so view-ending forwards serialize
    /// correctly — see issue #228.
    /// Version 3 added fused compiled optimizer configuration and transient
    /// state to training plans so saved plans resume Adam-family moments and
    /// optimizer-specific scalar state instead of restarting fresh.
    /// Version 4 adds the L-BFGS, trust-region, and ADMM optimizer extras to
    /// the fused-checkpoint payload. Version 3 readers and writers disagree on
    /// that payload width, so accepting a version 3 plan would misalign every
    /// field that follows it.
    /// Version 5 adds Fletcher-Reeves conjugate-gradient scalar state to the
    /// same payload. Version 4 plans do not contain that value and must be
    /// rejected rather than shifting the following parameter-state fields.
    /// Version 6 records the complete ordered mutable-input tensor ID list for
    /// inference plans. Earlier versions retained only the first input slot.
    /// Version 7 adds LAMB's trust-ratio clip and bias-correction switch to the fused-optimizer extras. Version 6
    /// plans do not contain them and must be rejected rather than shifting every field that follows. It also adds the
    /// int8 moment-storage minimum quantized length (smaller parameters keep fp32 moments).
    /// Version 8 adds the AMSGrad decoupled-weight-decay switch (AdamW + AMSGrad) to the fused-optimizer extras. It
    /// selects the algorithm, so version 7 plans (which lack it) are rejected rather than read misaligned.
    /// Version 9 adds AMSGrad's bias-correction switch (Reddi et al. 2018, Algorithm 2 when set). It changes the
    /// update rule, so version 8 plans are rejected rather than read misaligned.
    /// Version 10 adds AMSGrad's exact betas (AmsgradExactBeta1/2): the paper variant then weights gradients by the
    /// caller's 1 - beta rather than 1 - (float)beta, so version 9 plans are rejected rather than read misaligned.
    /// Version 11 writes the fused optimizer's beta1, beta2, epsilon and weight decay as double instead of float, so a
    /// double plan keeps the caller's exact hyperparameters; version 10 plans are rejected rather than read misaligned.
    /// Version 12 adds the TagInt32Tensor saved-state entry (a GPU ReduceMax's argmax): version 11 readers do not know
    /// the tag, so they must reject these plans by version rather than fail on it mid-read.
    /// Version 13 adds TensorFlagExternal tensor-table entries (a reference to a tensor the loader supplies instead of
    /// stored data). Version 12 readers would allocate them as zero tensors, so they must reject these plans by version.
    /// Version 14 adds the SGD-momentum learning-rate-in-velocity switch (FusedOptimizerExtras.VelocityIncludesLearningRate)
    /// to the fused-optimizer extras. It selects the update rule, so version 13 plans are rejected rather than read misaligned.
    /// </remarks>
    // Version 15 preserves gradient boundaries, accepted parameter ages and coupled optimizers' fixed active domains.
    // Version 17 adds element-wise gradient value clipping (MaxGradValue) and TF-RMSProp extras
    // (InitialMeanSquare, EpsilonInsideRoot).
    internal const ushort CurrentFormatVersion = 17;
    // Same plan layout as v17, with marker 2 in the optimizer section. Older training
    // readers must reject these files at the header, before rebuilding a graph.
    internal const ushort DoubleOptimizerFormatVersion = 18;

    /// <summary>
    /// Tensor-codec version. Semantically distinct from the format version:
    /// same binary layout but different compiler/optimization output. A plan
    /// compiled under codec V2 might produce different intermediate shapes
    /// than codec V1 — the loader checks this and returns null (forces
    /// recompile) rather than silently mis-replaying.
    /// </summary>
    internal const int TensorCodecVersion = 2;

    // ── Plan type ───────────────────────────────────────────────────────────
    internal const byte PlanTypeInference = 0;
    internal const byte PlanTypeTraining  = 1;

    // ── Element type codes ──────────────────────────────────────────────────
    internal const byte ElementTypeFloat   = 0;
    internal const byte ElementTypeDouble  = 1;
    internal const byte ElementTypeInt32   = 2;
    internal const byte ElementTypeInt64   = 3;
    internal const byte ElementTypeFloat16 = 4;

    /// <summary>
    /// Returns the element type code for a given CLR type, or throws if
    /// the type isn't supported by the serialization format.
    /// </summary>
    internal static byte GetElementTypeCode<T>()
    {
        if (typeof(T) == typeof(float))  return ElementTypeFloat;
        if (typeof(T) == typeof(double)) return ElementTypeDouble;
        if (typeof(T) == typeof(int))    return ElementTypeInt32;
        if (typeof(T) == typeof(long))   return ElementTypeInt64;
        throw new NotSupportedException(
            $"Plan serialization does not support element type {typeof(T).FullName}. " +
            "Supported types: float, double, int, long.");
    }

    /// <summary>
    /// Returns the byte size of one element for the given type code.
    /// </summary>
    internal static int ElementSize(byte typeCode) => typeCode switch
    {
        ElementTypeFloat   => 4,
        ElementTypeDouble  => 8,
        ElementTypeInt32   => 4,
        ElementTypeInt64   => 8,
        ElementTypeFloat16 => 2,
        _ => throw new NotSupportedException($"Unknown element type code: {typeCode}"),
    };

    // ── SavedState type tags ────────────────────────────────────────────────
    // Used by SavedStateSerializer to disambiguate object[] entries.
    internal const byte TagNull       = 0x00;
    internal const byte TagInt32      = 0x01;
    internal const byte TagInt32Array = 0x02;
    internal const byte TagDouble     = 0x03;
    internal const byte TagTensorRef  = 0x04; // references a tensor table ID
    internal const byte TagBool       = 0x05;
    internal const byte TagFloat      = 0x06;
    internal const byte TagString     = 0x07;
    internal const byte TagByteArray  = 0x08;
    internal const byte TagEnum       = 0x09; // assembly-qualified type name + int value
    internal const byte TagInt64      = 0x0A;
    internal const byte TagInt64Array = 0x0B; // long[] — used by index snapshots that may exceed int.MaxValue (large-vocab embeddings)
    internal const byte TagBoolArray  = 0x0C;
    internal const byte TagFusedActivationParams = 0x0D;
    internal const byte TagInt32Tensor = 0x0E; // shape + values: a device argmax a float plan's GPU ReduceMax keeps

    // ── MultiHeadAttentionForward saved-state schema ───────────────────────
    internal const int MultiHeadAttentionInputCount = 5;
    internal const int MultiHeadAttentionSavedStateCount = 3;
    internal const int MultiHeadAttentionNumHeadsStateIndex = 0;
    internal const int MultiHeadAttentionMaskDataStateIndex = 1;
    internal const int MultiHeadAttentionMaskShapeStateIndex = 2;

    // ── Tensor table flags ──────────────────────────────────────────────────
    internal const byte TensorFlagWeight       = 0x01; // model parameter
    internal const byte TensorFlagLeafInput    = 0x02; // external input
    internal const byte TensorFlagIntermediate = 0x04; // pre-allocated buffer
    internal const byte TensorFlagHasData      = 0x08; // data section follows (weights have data; intermediates don't)
    // The tensor is not stored: the plan references one of the tensors the loader supplies (a portable program's
    // parameters and constants, by value id), so the plan runs on the caller's live weights and holds no copy of them.
    internal const byte TensorFlagExternal     = 0x10;

    // ── Training step gradient flags & descriptor bounds ────────────────────
    internal const byte OpGradientFlagRecordedUnderNoGrad = 0x01;
    internal const byte OpGradientFlagHasBackward         = 0x02;
    internal const byte OpGradientFlagsMask               = OpGradientFlagRecordedUnderNoGrad | OpGradientFlagHasBackward;

    // Conservative minimum byte width of one serialized training op descriptor:
    // opType(1) + nameLen(4) + gradientFlags(1) + derivativeCount(4) + inputCount(4).
    internal const int MinTrainingStepDescriptorBytes = 14;

    // Upper bound on the elements a plan file may make the reader allocate (every tensor in the table, data-bearing or
    // not), unless the caller passes its own. A plan names its intermediate buffers by shape only, so without a bound a
    // few bytes could ask for gigabytes.
    internal const long DefaultMaxTableElements = 1L << 31;
}
