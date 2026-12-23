namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>The algorithm that computes a singular value decomposition.</summary>
/// <remarks>
/// Both methods return singular vectors that are orthonormal to rounding and reproduce the matrix to rounding.
/// They differ in speed and in the accuracy of singular values that are tiny compared with the largest one. Measured in
/// double precision on random 8 x 8 to 48 x 48 matrices whose rows or columns were scaled by factors from 1 down to 1e-20:
/// Jacobi had every singular value right to a relative error of 5e-13 or less. Divide and conquer was right to 3e-16 times the
/// largest one, which leaves about 6 digits of a value 1e-9 times the largest one and none of a value below 1e-16 times it.
/// </remarks>
public enum SvdMethod
{
    /// <summary>
    /// <see cref="Jacobi"/> when the smaller dimension is at most 16, else <see cref="DivideAndConquer"/>. Only
    /// the shape decides, never the values. Element types other than float and double always use Jacobi.
    /// </summary>
    Auto = 0,

    /// <summary>
    /// One-sided Jacobi rotations after a pivoted QR factorization, as LAPACK's gejsv. When rows or columns only
    /// differ in scale, even singular values far below 1e-16 times the largest one keep all their digits. Choose
    /// it when a rank, condition number or pseudoinverse depends on such values, for example for features in very different
    /// units that cannot be rescaled first. It takes one to four times as long.
    /// </summary>
    Jacobi = 1,

    /// <summary>
    /// Reduction to bidiagonal form and divide and conquer, as LAPACK's gesdd, which numpy.linalg.svd and
    /// torch.linalg.svd use on the CPU. Every singular value is accurate to about 1e-15 times the largest one, so
    /// smaller values carry no correct digits. float and double only.
    /// </summary>
    DivideAndConquer = 2,
}
