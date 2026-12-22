using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Groups;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// CPU implementation of advanced algebraic operations.
/// </summary>
/// <remarks>
/// <para>
/// CpuAdvancedAlgebraEngine provides batch operations for octonions, multivectors,
/// and Lie groups on the CPU. It delegates to the existing algebraic type methods
/// while providing efficient batch processing.
/// </para>
/// <para><b>For Beginners:</b> This class handles the actual computation for advanced
/// mathematical operations like octonion multiplication and Lie group exponentials.
/// It runs on your CPU - a GPU version would run the same operations faster on graphics hardware.
/// </para>
/// </remarks>
public sealed class CpuAdvancedAlgebraEngine : IAdvancedAlgebraEngine
{
    /// <summary>
    /// Singleton instance for convenience.
    /// </summary>
    public static CpuAdvancedAlgebraEngine Instance { get; } = new CpuAdvancedAlgebraEngine();

    #region Octonion Batch Operations

    /// <inheritdoc/>
    public Octonion<T>[] OctonionMultiplyBatch<T>(Octonion<T>[] left, Octonion<T>[] right)
    {
        if (left is null) throw new ArgumentNullException(nameof(left));
        if (right is null) throw new ArgumentNullException(nameof(right));
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Left and right arrays must have the same length.");
        }

        int n = left.Length;
        var result = new Octonion<T>[n];
        if (typeof(T) == typeof(float))
        {
            var l = Unsafe.As<Octonion<T>[], Octonion<float>[]>(ref left);
            var r = Unsafe.As<Octonion<T>[], Octonion<float>[]>(ref right);
            var dst = Unsafe.As<Octonion<T>[], Octonion<float>[]>(ref result);
            for (int i = 0; i < n; i++) dst[i] = MulFloat(in l[i], in r[i]);
            return result;
        }
        if (typeof(T) == typeof(double))
        {
            var l = Unsafe.As<Octonion<T>[], Octonion<double>[]>(ref left);
            var r = Unsafe.As<Octonion<T>[], Octonion<double>[]>(ref right);
            var dst = Unsafe.As<Octonion<T>[], Octonion<double>[]>(ref result);
            for (int i = 0; i < n; i++) dst[i] = MulDouble(in l[i], in r[i]);
            return result;
        }
        for (int i = 0; i < n; i++)
        {
            result[i] = left[i] * right[i];
        }

        return result;
    }

    /// <inheritdoc/>
    public Octonion<T>[] OctonionAddBatch<T>(Octonion<T>[] left, Octonion<T>[] right)
    {
        if (left is null) throw new ArgumentNullException(nameof(left));
        if (right is null) throw new ArgumentNullException(nameof(right));
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Left and right arrays must have the same length.");
        }

        int n = left.Length;
        var result = new Octonion<T>[n];
        if (typeof(T) == typeof(float))
        {
            var l = Unsafe.As<Octonion<T>[], Octonion<float>[]>(ref left);
            var r = Unsafe.As<Octonion<T>[], Octonion<float>[]>(ref right);
            var dst = Unsafe.As<Octonion<T>[], Octonion<float>[]>(ref result);
            for (int i = 0; i < n; i++)
            {
                ref readonly var a = ref l[i];
                ref readonly var b = ref r[i];
                dst[i] = new Octonion<float>(a.Scalar + b.Scalar, a.E1 + b.E1, a.E2 + b.E2, a.E3 + b.E3,
                    a.E4 + b.E4, a.E5 + b.E5, a.E6 + b.E6, a.E7 + b.E7);
            }
            return result;
        }
        if (typeof(T) == typeof(double))
        {
            var l = Unsafe.As<Octonion<T>[], Octonion<double>[]>(ref left);
            var r = Unsafe.As<Octonion<T>[], Octonion<double>[]>(ref right);
            var dst = Unsafe.As<Octonion<T>[], Octonion<double>[]>(ref result);
            for (int i = 0; i < n; i++)
            {
                ref readonly var a = ref l[i];
                ref readonly var b = ref r[i];
                dst[i] = new Octonion<double>(a.Scalar + b.Scalar, a.E1 + b.E1, a.E2 + b.E2, a.E3 + b.E3,
                    a.E4 + b.E4, a.E5 + b.E5, a.E6 + b.E6, a.E7 + b.E7);
            }
            return result;
        }
        for (int i = 0; i < n; i++)
        {
            result[i] = left[i] + right[i];
        }

        return result;
    }

    /// <inheritdoc/>
    public Octonion<T>[] OctonionConjugateBatch<T>(Octonion<T>[] octonions)
    {
        if (octonions is null) throw new ArgumentNullException(nameof(octonions));

        int n = octonions.Length;
        var result = new Octonion<T>[n];
        if (typeof(T) == typeof(float))
        {
            var s = Unsafe.As<Octonion<T>[], Octonion<float>[]>(ref octonions);
            var dst = Unsafe.As<Octonion<T>[], Octonion<float>[]>(ref result);
            for (int i = 0; i < n; i++)
            {
                ref readonly var a = ref s[i];
                dst[i] = new Octonion<float>(a.Scalar, -a.E1, -a.E2, -a.E3, -a.E4, -a.E5, -a.E6, -a.E7);
            }
            return result;
        }
        if (typeof(T) == typeof(double))
        {
            var s = Unsafe.As<Octonion<T>[], Octonion<double>[]>(ref octonions);
            var dst = Unsafe.As<Octonion<T>[], Octonion<double>[]>(ref result);
            for (int i = 0; i < n; i++)
            {
                ref readonly var a = ref s[i];
                dst[i] = new Octonion<double>(a.Scalar, -a.E1, -a.E2, -a.E3, -a.E4, -a.E5, -a.E6, -a.E7);
            }
            return result;
        }
        for (int i = 0; i < n; i++)
        {
            result[i] = octonions[i].Conjugate();
        }

        return result;
    }

    /// <inheritdoc/>
    public T[] OctonionNormBatch<T>(Octonion<T>[] octonions)
    {
        if (octonions is null) throw new ArgumentNullException(nameof(octonions));

        int n = octonions.Length;
        var result = new T[n];
        if (typeof(T) == typeof(float))
        {
            var s = Unsafe.As<Octonion<T>[], Octonion<float>[]>(ref octonions);
            var dst = Unsafe.As<T[], float[]>(ref result);
            for (int i = 0; i < n; i++)
            {
                ref readonly var a = ref s[i];
                float sq = a.Scalar * a.Scalar + a.E1 * a.E1 + a.E2 * a.E2 + a.E3 * a.E3
                         + a.E4 * a.E4 + a.E5 * a.E5 + a.E6 * a.E6 + a.E7 * a.E7;
#if NET5_0_OR_GREATER
                dst[i] = MathF.Sqrt(sq);
#else
                dst[i] = (float)Math.Sqrt(sq);
#endif
            }
            return result;
        }
        if (typeof(T) == typeof(double))
        {
            var s = Unsafe.As<Octonion<T>[], Octonion<double>[]>(ref octonions);
            var dst = Unsafe.As<T[], double[]>(ref result);
            for (int i = 0; i < n; i++)
            {
                ref readonly var a = ref s[i];
                double sq = a.Scalar * a.Scalar + a.E1 * a.E1 + a.E2 * a.E2 + a.E3 * a.E3
                          + a.E4 * a.E4 + a.E5 * a.E5 + a.E6 * a.E6 + a.E7 * a.E7;
                dst[i] = Math.Sqrt(sq);
            }
            return result;
        }
        for (int i = 0; i < n; i++)
        {
            result[i] = octonions[i].Magnitude;
        }

        return result;
    }

    /// <inheritdoc/>
    public Octonion<T>[,] OctonionMatMul<T>(Octonion<T>[,] input, Octonion<T>[,] weight)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (weight is null) throw new ArgumentNullException(nameof(weight));

        int batchSize = input.GetLength(0);
        int inputFeatures = input.GetLength(1);
        int outputFeatures = weight.GetLength(0);
        int weightInputFeatures = weight.GetLength(1);

        if (inputFeatures != weightInputFeatures)
        {
            throw new ArgumentException(
                $"Input features ({inputFeatures}) must match weight input dimension ({weightInputFeatures}).");
        }

        var result = new Octonion<T>[batchSize, outputFeatures];
        if (typeof(T) == typeof(float))
        {
            var inp = Unsafe.As<Octonion<T>[,], Octonion<float>[,]>(ref input);
            var wgt = Unsafe.As<Octonion<T>[,], Octonion<float>[,]>(ref weight);
            var dst = Unsafe.As<Octonion<T>[,], Octonion<float>[,]>(ref result);
            for (int b = 0; b < batchSize; b++)
            {
                for (int o = 0; o < outputFeatures; o++)
                {
                    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
                    for (int i = 0; i < inputFeatures; i++)
                    {
                        var p = MulFloat(in wgt[o, i], in inp[b, i]);
                        s0 += p.Scalar; s1 += p.E1; s2 += p.E2; s3 += p.E3;
                        s4 += p.E4; s5 += p.E5; s6 += p.E6; s7 += p.E7;
                    }
                    dst[b, o] = new Octonion<float>(s0, s1, s2, s3, s4, s5, s6, s7);
                }
            }
            return result;
        }
        if (typeof(T) == typeof(double))
        {
            var inp = Unsafe.As<Octonion<T>[,], Octonion<double>[,]>(ref input);
            var wgt = Unsafe.As<Octonion<T>[,], Octonion<double>[,]>(ref weight);
            var dst = Unsafe.As<Octonion<T>[,], Octonion<double>[,]>(ref result);
            for (int b = 0; b < batchSize; b++)
            {
                for (int o = 0; o < outputFeatures; o++)
                {
                    double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
                    for (int i = 0; i < inputFeatures; i++)
                    {
                        var p = MulDouble(in wgt[o, i], in inp[b, i]);
                        s0 += p.Scalar; s1 += p.E1; s2 += p.E2; s3 += p.E3;
                        s4 += p.E4; s5 += p.E5; s6 += p.E6; s7 += p.E7;
                    }
                    dst[b, o] = new Octonion<double>(s0, s1, s2, s3, s4, s5, s6, s7);
                }
            }
            return result;
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var zero = new Octonion<T>(ops.Zero, ops.Zero, ops.Zero, ops.Zero,
                                   ops.Zero, ops.Zero, ops.Zero, ops.Zero);

        for (int b = 0; b < batchSize; b++)
        {
            for (int o = 0; o < outputFeatures; o++)
            {
                Octonion<T> sum = zero;
                for (int i = 0; i < inputFeatures; i++)
                {
                    // Note: Octonion multiplication is non-associative, so order matters
                    sum = sum + (weight[o, i] * input[b, i]);
                }
                result[b, o] = sum;
            }
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Octonion<float> MulFloat(in Octonion<float> a, in Octonion<float> b)
    {
        float a0 = a.Scalar, a1 = a.E1, a2 = a.E2, a3 = a.E3, a4 = a.E4, a5 = a.E5, a6 = a.E6, a7 = a.E7;
        float b0 = b.Scalar, b1 = b.E1, b2 = b.E2, b3 = b.E3, b4 = b.E4, b5 = b.E5, b6 = b.E6, b7 = b.E7;
        return new Octonion<float>(
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3 - a4 * b4 - a5 * b5 - a6 * b6 - a7 * b7,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2 + a4 * b5 - a5 * b4 - a6 * b7 + a7 * b6,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1 + a4 * b6 + a5 * b7 - a6 * b4 - a7 * b5,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0 + a4 * b7 - a5 * b6 + a6 * b5 - a7 * b4,
            a0 * b4 - a1 * b5 - a2 * b6 - a3 * b7 + a4 * b0 + a5 * b1 + a6 * b2 + a7 * b3,
            a0 * b5 + a1 * b4 - a2 * b7 + a3 * b6 - a4 * b1 + a5 * b0 - a6 * b3 + a7 * b2,
            a0 * b6 + a1 * b7 + a2 * b4 - a3 * b5 - a4 * b2 + a5 * b3 + a6 * b0 - a7 * b1,
            a0 * b7 - a1 * b6 + a2 * b5 + a3 * b4 - a4 * b3 - a5 * b2 + a6 * b1 + a7 * b0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Octonion<double> MulDouble(in Octonion<double> a, in Octonion<double> b)
    {
        double a0 = a.Scalar, a1 = a.E1, a2 = a.E2, a3 = a.E3, a4 = a.E4, a5 = a.E5, a6 = a.E6, a7 = a.E7;
        double b0 = b.Scalar, b1 = b.E1, b2 = b.E2, b3 = b.E3, b4 = b.E4, b5 = b.E5, b6 = b.E6, b7 = b.E7;
        return new Octonion<double>(
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3 - a4 * b4 - a5 * b5 - a6 * b6 - a7 * b7,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2 + a4 * b5 - a5 * b4 - a6 * b7 + a7 * b6,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1 + a4 * b6 + a5 * b7 - a6 * b4 - a7 * b5,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0 + a4 * b7 - a5 * b6 + a6 * b5 - a7 * b4,
            a0 * b4 - a1 * b5 - a2 * b6 - a3 * b7 + a4 * b0 + a5 * b1 + a6 * b2 + a7 * b3,
            a0 * b5 + a1 * b4 - a2 * b7 + a3 * b6 - a4 * b1 + a5 * b0 - a6 * b3 + a7 * b2,
            a0 * b6 + a1 * b7 + a2 * b4 - a3 * b5 - a4 * b2 + a5 * b3 + a6 * b0 - a7 * b1,
            a0 * b7 - a1 * b6 + a2 * b5 + a3 * b4 - a4 * b3 - a5 * b2 + a6 * b1 + a7 * b0);
    }

    #endregion

    #region Multivector/Clifford Batch Operations

    /// <inheritdoc/>
    public Multivector<T>[] GeometricProductBatch<T>(Multivector<T>[] left, Multivector<T>[] right)
    {
        if (left is null) throw new ArgumentNullException(nameof(left));
        if (right is null) throw new ArgumentNullException(nameof(right));
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Left and right arrays must have the same length.");
        }

        var result = new Multivector<T>[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            result[i] = left[i].GeometricProduct(right[i]);
        }

        return result;
    }

    /// <inheritdoc/>
    public Multivector<T>[] WedgeProductBatch<T>(Multivector<T>[] left, Multivector<T>[] right)
    {
        if (left is null) throw new ArgumentNullException(nameof(left));
        if (right is null) throw new ArgumentNullException(nameof(right));
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Left and right arrays must have the same length.");
        }

        var result = new Multivector<T>[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            result[i] = left[i].OuterProduct(right[i]);
        }

        return result;
    }

    /// <inheritdoc/>
    public Multivector<T>[] InnerProductBatch<T>(Multivector<T>[] left, Multivector<T>[] right)
    {
        if (left is null) throw new ArgumentNullException(nameof(left));
        if (right is null) throw new ArgumentNullException(nameof(right));
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Left and right arrays must have the same length.");
        }

        var result = new Multivector<T>[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            result[i] = left[i].InnerProduct(right[i]);
        }

        return result;
    }

    /// <inheritdoc/>
    public Multivector<T>[] MultivectorAddBatch<T>(Multivector<T>[] left, Multivector<T>[] right)
    {
        if (left is null) throw new ArgumentNullException(nameof(left));
        if (right is null) throw new ArgumentNullException(nameof(right));
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Left and right arrays must have the same length.");
        }

        var result = new Multivector<T>[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            result[i] = left[i] + right[i];
        }

        return result;
    }

    /// <inheritdoc/>
    public Multivector<T>[] MultivectorReverseBatch<T>(Multivector<T>[] multivectors)
    {
        if (multivectors is null) throw new ArgumentNullException(nameof(multivectors));

        var result = new Multivector<T>[multivectors.Length];
        for (int i = 0; i < multivectors.Length; i++)
        {
            result[i] = multivectors[i].Reverse();
        }

        return result;
    }

    /// <inheritdoc/>
    public Multivector<T>[] GradeProjectBatch<T>(Multivector<T>[] multivectors, int grade)
    {
        if (multivectors is null) throw new ArgumentNullException(nameof(multivectors));
        if (grade < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(grade), "Grade must be non-negative.");
        }

        var ops = MathHelper.GetNumericOperations<T>();
        var result = new Multivector<T>[multivectors.Length];

        for (int i = 0; i < multivectors.Length; i++)
        {
            var mv = multivectors[i];
            var algebra = mv.Algebra;
            var coeffs = new T[mv.BasisCount];

            // Only keep coefficients of the specified grade
            for (int blade = 0; blade < mv.BasisCount; blade++)
            {
                if (algebra.GetGrade(blade) == grade)
                {
                    coeffs[blade] = mv[blade];
                }
                else
                {
                    coeffs[blade] = ops.Zero;
                }
            }

            result[i] = new Multivector<T>(algebra, coeffs);
        }

        return result;
    }

    #endregion

    #region Lie Group Batch Operations

    /// <inheritdoc/>
    public So3<T>[] So3ExpBatch<T>(So3Group<T> group, Vector<T>[] tangentVectors)
    {
        if (group is null) throw new ArgumentNullException(nameof(group));
        if (tangentVectors is null) throw new ArgumentNullException(nameof(tangentVectors));

        var result = new So3<T>[tangentVectors.Length];
        for (int i = 0; i < tangentVectors.Length; i++)
        {
            result[i] = group.Exp(tangentVectors[i]);
        }

        return result;
    }

    /// <inheritdoc/>
    public Vector<T>[] So3LogBatch<T>(So3Group<T> group, So3<T>[] rotations)
    {
        if (group is null) throw new ArgumentNullException(nameof(group));
        if (rotations is null) throw new ArgumentNullException(nameof(rotations));

        var result = new Vector<T>[rotations.Length];
        for (int i = 0; i < rotations.Length; i++)
        {
            result[i] = group.Log(rotations[i]);
        }

        return result;
    }

    /// <inheritdoc/>
    public So3<T>[] So3ComposeBatch<T>(So3Group<T> group, So3<T>[] left, So3<T>[] right)
    {
        if (group is null) throw new ArgumentNullException(nameof(group));
        if (left is null) throw new ArgumentNullException(nameof(left));
        if (right is null) throw new ArgumentNullException(nameof(right));
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Left and right arrays must have the same length.");
        }

        var result = new So3<T>[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            result[i] = group.Compose(left[i], right[i]);
        }

        return result;
    }

    /// <inheritdoc/>
    public Se3<T>[] Se3ExpBatch<T>(Se3Group<T> group, Vector<T>[] tangentVectors)
    {
        if (group is null) throw new ArgumentNullException(nameof(group));
        if (tangentVectors is null) throw new ArgumentNullException(nameof(tangentVectors));

        var result = new Se3<T>[tangentVectors.Length];
        for (int i = 0; i < tangentVectors.Length; i++)
        {
            result[i] = group.Exp(tangentVectors[i]);
        }

        return result;
    }

    /// <inheritdoc/>
    public Vector<T>[] Se3LogBatch<T>(Se3Group<T> group, Se3<T>[] transforms)
    {
        if (group is null) throw new ArgumentNullException(nameof(group));
        if (transforms is null) throw new ArgumentNullException(nameof(transforms));

        var result = new Vector<T>[transforms.Length];
        for (int i = 0; i < transforms.Length; i++)
        {
            result[i] = group.Log(transforms[i]);
        }

        return result;
    }

    /// <inheritdoc/>
    public Se3<T>[] Se3ComposeBatch<T>(Se3Group<T> group, Se3<T>[] left, Se3<T>[] right)
    {
        if (group is null) throw new ArgumentNullException(nameof(group));
        if (left is null) throw new ArgumentNullException(nameof(left));
        if (right is null) throw new ArgumentNullException(nameof(right));
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Left and right arrays must have the same length.");
        }

        var result = new Se3<T>[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            result[i] = group.Compose(left[i], right[i]);
        }

        return result;
    }

    /// <inheritdoc/>
    public Matrix<T>[] So3AdjointBatch<T>(So3Group<T> group, So3<T>[] rotations)
    {
        if (group is null) throw new ArgumentNullException(nameof(group));
        if (rotations is null) throw new ArgumentNullException(nameof(rotations));

        var result = new Matrix<T>[rotations.Length];
        for (int i = 0; i < rotations.Length; i++)
        {
            result[i] = group.Adjoint(rotations[i]);
        }

        return result;
    }

    #endregion
}
