namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>The algorithm that computes a singular value decomposition.</summary>
/// <remarks>
/// Both methods return singular vectors that are orthonormal to rounding and reproduce the matrix to rounding.
/// They differ in speed and in the accuracy of singular values that are tiny compared with the largest one.
/// </remarks>
public enum SvdMethod
{
    /// <summary>
    /// <see cref="Jacobi"/> when the smaller dimension is at most 64, else <see cref="DivideAndConquer"/>. Only
    /// the shape decides, never the values. Element types other than float and double always use Jacobi.
    /// </summary>
    Auto = 0,

    /// <summary>
    /// One-sided Jacobi rotations after a pivoted QR factorization, as LAPACK's gejsv. When rows or columns only
    /// differ in scale, even singular values far below 1e-16 times the largest one keep all their digits. Choose
    /// it when a rank, condition number or pseudoinverse depends on such values. It takes about twice as long.
    /// </summary>
    Jacobi = 1,

    /// <summary>
    /// Reduction to bidiagonal form and divide and conquer, as LAPACK's gesdd, which numpy.linalg.svd and
    /// torch.linalg.svd use on the CPU. Every singular value is accurate to about 1e-15 times the largest one, so
    /// smaller values carry no correct digits. float and double only.
    /// </summary>
    DivideAndConquer = 2,
}
