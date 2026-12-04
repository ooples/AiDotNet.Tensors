using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// The read-only contracts of JIT-emitted GEMM kernels, one thunk per kernel signature.
/// </summary>
/// <remarks>
/// A kernel emitted at run time is called through an unmanaged function pointer, whose parameters cannot carry
/// <see cref="ReadOnlyOperandAttribute"/>. As for an <c>extern</c>, the contract is stated by a declaration instead: each
/// thunk here only forwards its parameters, and its <see cref="ReadOnlyOperandAttribute"/> parameters are the operands
/// the emitted code only loads (A, B and the bias; C is the accumulator it writes). The read-only analyzer accepts a
/// function-pointer call only from such a thunk, so every new kernel signature has to state its contract here.
/// </remarks>
internal static unsafe class JitKernelCalls
{
#if NET5_0_OR_GREATER   // the platform-default unmanaged calling convention
    /// <summary>C[6×w] (+)= A·B (+ bias) for one register tile: (a, b, c, k, bias).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Tile(nint kernel, [ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* c, long k,
        [ReadOnlyOperand] float* bias)
        => ((delegate* unmanaged<float*, float*, float*, long, float*, void>)kernel)(a, b, c, k, bias);

    /// <summary>The double-precision <see cref="Tile(nint, float*, float*, float*, long, float*)"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Tile(nint kernel, [ReadOnlyOperand] double* a, [ReadOnlyOperand] double* b, double* c, long k,
        [ReadOnlyOperand] double* bias)
        => ((delegate* unmanaged<double*, double*, double*, long, double*, void>)kernel)(a, b, c, k, bias);

    /// <summary>The 6×16 panel kernel: C += packedA · packedB over kc steps and njr column tiles.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Panel(nint kernel, [ReadOnlyOperand] float* packedA, [ReadOnlyOperand] float* packedB, float* c,
        long ldc, long kc, long njr)
        => ((delegate* unmanaged<float*, float*, float*, long, long, long, void>)kernel)(packedA, packedB, c, ldc, kc, njr);

#endif

    /// <summary>The fat kernel: the whole full-row-block output region of one matmul in one call.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Fat(nint kernel, [ReadOnlyOperand] float* a, [ReadOnlyOperand] float* b, float* c)
        => ((delegate* unmanaged[Stdcall]<float*, float*, float*, void>)kernel)(a, b, c);

    /// <summary>The AVX2 row-block kernel: one row-block of C across ncb column blocks.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void RowBlock(delegate* unmanaged[Cdecl]<float*, float*, float*, long, long, long, long, long, void> kernel,
        [ReadOnlyOperand] float* aRow, [ReadOnlyOperand] float* b, float* cRow, long lda, long k, long ldb, long ldc, long ncb)
        => kernel(aRow, b, cRow, lda, k, ldb, ldc, ncb);
}
