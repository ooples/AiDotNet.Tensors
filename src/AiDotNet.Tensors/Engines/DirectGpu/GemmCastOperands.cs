// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Where an autocast GEMM's 16-bit operand casts may live instead of the per-GEMM scratch (#1751): the GEMMs a thread
/// issues while one is entered ask it for each operand first. A compiled step's linear layer keeps the casts of its
/// input and weights for its backward, and its backward shares the output gradient's cast between its two GEMMs: on
/// the parity CNN FP16 step each linear backward cast its three operands four times, once per GEMM operand.
/// </summary>
internal abstract class GemmCastOperands
{
    [ThreadStatic] private static GemmCastOperands? t_current;

    /// <summary>The operands entered on this thread, or null.</summary>
    internal static GemmCastOperands? Current => t_current;

    /// <summary>Enters <paramref name="operands"/> for this thread until the returned scope is disposed.</summary>
    internal static IDisposable Enter(GemmCastOperands operands) => new Scope(operands);

    /// <summary>
    /// A buffer of at least <paramref name="words"/> floats that holds (<paramref name="filled"/>) or is to receive
    /// the first <paramref name="count"/> elements at <paramref name="source"/> rounded to the 16-bit
    /// <paramref name="castType"/>; null: the GEMM casts into its own scratch.
    /// </summary>
    internal abstract IGpuBuffer? Resolve(IDirectGpuBackend backend, IntPtr source, long count, int castType, int words,
        out bool filled);

    private sealed class Scope : IDisposable
    {
        private readonly GemmCastOperands? _outer;
        private bool _disposed;

        public Scope(GemmCastOperands operands)
        {
            _outer = t_current;
            t_current = operands;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            t_current = _outer;
        }
    }
}
