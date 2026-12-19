using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Groups;

/// <summary>
/// Lie group operations for SE(3).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
public sealed class Se3Group<T> : ILieGroup<T, Se3<T>>
{
    private readonly INumericOperations<T> _ops;
    private readonly So3Group<T> _so3;

    public Se3Group()
    {
        _ops = MathHelper.GetNumericOperations<T>();
        _so3 = new So3Group<T>();
    }

    public Se3<T> Identity => new Se3<T>(So3<T>.Identity, new Vector<T>(new[] { _ops.Zero, _ops.Zero, _ops.Zero }));

    public Se3<T> Compose(Se3<T> a, Se3<T> b)
    {
        var rotation = _so3.Compose(a.Rotation, b.Rotation);
        var rotated = Multiply(a.Rotation.Matrix, b.Translation);
        var translation = Add(a.Translation, rotated);
        return new Se3<T>(rotation, translation);
    }

    public Se3<T> Inverse(Se3<T> value)
    {
        var rotationInv = _so3.Inverse(value.Rotation);
        var neg = Negate(value.Translation);
        var translationInv = Multiply(rotationInv.Matrix, neg);
        return new Se3<T>(rotationInv, translationInv);
    }

    public Se3<T> Exp(Vector<T> tangent)
    {
        if (tangent.Length != 6)
            throw new ArgumentException("SE(3) tangent vectors must be length 6.");

        if (typeof(T) == typeof(float)) return ExpFloat(tangent);
        if (typeof(T) == typeof(double)) return ExpDouble(tangent);

        var omega = new Vector<T>(new[] { tangent[0], tangent[1], tangent[2] });
        var v = new Vector<T>(new[] { tangent[3], tangent[4], tangent[5] });

        var rotation = _so3.Exp(omega);
        var vMatrix = BuildVMatrix(omega);
        var translation = Multiply(vMatrix, v);
        return new Se3<T>(rotation, translation);
    }

    public Vector<T> Log(Se3<T> value)
    {
        if (typeof(T) == typeof(float)) return LogFloat(value);
        if (typeof(T) == typeof(double)) return LogDouble(value);

        var omega = _so3.Log(value.Rotation);
        double wx = Convert.ToDouble(omega[0]);
        double wy = Convert.ToDouble(omega[1]);
        double wz = Convert.ToDouble(omega[2]);
        double theta = Math.Sqrt(wx * wx + wy * wy + wz * wz);

        double[,] k = new double[3, 3]
        {
            { 0.0, -wz,  wy },
            {  wz, 0.0, -wx },
            { -wy,  wx, 0.0 }
        };
        double[,] k2 = Multiply(k, k);

        double a;
        if (theta < 1e-8)
        {
            a = 1.0 / 12.0;
        }
        else
        {
            a = (1.0 / (theta * theta)) - (1.0 + Math.Cos(theta)) / (2.0 * theta * Math.Sin(theta));
        }

        double[,] vInv = new double[3, 3];
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                double identity = i == j ? 1.0 : 0.0;
                vInv[i, j] = identity - 0.5 * k[i, j] + a * k2[i, j];
            }
        }

        var v = Multiply(vInv, value.Translation);
        return new Vector<T>(new[]
        {
            omega[0],
            omega[1],
            omega[2],
            v[0],
            v[1],
            v[2]
        });
    }

    public Matrix<T> Adjoint(Se3<T> value)
    {
        if (typeof(T) == typeof(float)) return AdjointFloat(value);
        if (typeof(T) == typeof(double)) return AdjointDouble(value);

        var adj = new Matrix<T>(6, 6);
        var r = value.Rotation.Matrix;
        var tSkew = Skew(value.Translation);
        var tr = Multiply(tSkew, r);

        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                adj[i, j] = r[i, j];
                adj[i + 3, j + 3] = r[i, j];
                adj[i + 3, j] = tr[i, j];
            }
        }

        return adj;
    }

    private Matrix<T> BuildVMatrix(Vector<T> omega)
    {
        double wx = Convert.ToDouble(omega[0]);
        double wy = Convert.ToDouble(omega[1]);
        double wz = Convert.ToDouble(omega[2]);
        double theta = Math.Sqrt(wx * wx + wy * wy + wz * wz);

        double a;
        double b;
        if (theta < 1e-8)
        {
            a = 0.5 - theta * theta / 24.0;
            b = 1.0 / 6.0 - theta * theta / 120.0;
        }
        else
        {
            a = (1.0 - Math.Cos(theta)) / (theta * theta);
            b = (theta - Math.Sin(theta)) / (theta * theta * theta);
        }

        double[,] k = new double[3, 3]
        {
            { 0.0, -wz,  wy },
            {  wz, 0.0, -wx },
            { -wy,  wx, 0.0 }
        };
        double[,] k2 = Multiply(k, k);

        var vMatrix = new Matrix<T>(3, 3);
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                double identity = i == j ? 1.0 : 0.0;
                double value = identity + a * k[i, j] + b * k2[i, j];
                vMatrix[i, j] = _ops.FromDouble(value);
            }
        }

        return vMatrix;
    }

    private Vector<T> Multiply(Matrix<T> matrix, Vector<T> vector)
    {
        if (matrix.Columns != vector.Length)
            throw new ArgumentException("Matrix and vector dimensions are incompatible.");

        var result = new T[matrix.Rows];
        for (int i = 0; i < matrix.Rows; i++)
        {
            T sum = _ops.Zero;
            for (int j = 0; j < matrix.Columns; j++)
                sum = _ops.Add(sum, _ops.Multiply(matrix[i, j], vector[j]));
            result[i] = sum;
        }

        return new Vector<T>(result);
    }
    private Matrix<T> Multiply(Matrix<T> a, Matrix<T> b)
    {
        if (a.Columns != b.Rows)
            throw new ArgumentException("Matrix dimensions are incompatible for multiplication.");

        var result = new Matrix<T>(a.Rows, b.Columns);
        for (int i = 0; i < a.Rows; i++)
        {
            for (int j = 0; j < b.Columns; j++)
            {
                T sum = _ops.Zero;
                for (int k = 0; k < a.Columns; k++)
                    sum = _ops.Add(sum, _ops.Multiply(a[i, k], b[k, j]));
                result[i, j] = sum;
            }
        }

        return result;
    }

    private Vector<T> Multiply(double[,] matrix, Vector<T> vector)
    {
        if (matrix.GetLength(1) != vector.Length)
            throw new ArgumentException("Matrix and vector dimensions are incompatible.");

        var result = new T[matrix.GetLength(0)];
        for (int i = 0; i < matrix.GetLength(0); i++)
        {
            double sum = 0.0;
            for (int j = 0; j < matrix.GetLength(1); j++)
                sum += matrix[i, j] * Convert.ToDouble(vector[j]);
            result[i] = _ops.FromDouble(sum);
        }

        return new Vector<T>(result);
    }

    private Matrix<T> Skew(Vector<T> vector)
    {
        if (vector.Length != 3)
            throw new ArgumentException("Skew requires a 3D vector.");

        double x = Convert.ToDouble(vector[0]);
        double y = Convert.ToDouble(vector[1]);
        double z = Convert.ToDouble(vector[2]);

        var result = new Matrix<T>(3, 3);
        result[0, 0] = _ops.Zero;
        result[0, 1] = _ops.FromDouble(-z);
        result[0, 2] = _ops.FromDouble(y);
        result[1, 0] = _ops.FromDouble(z);
        result[1, 1] = _ops.Zero;
        result[1, 2] = _ops.FromDouble(-x);
        result[2, 0] = _ops.FromDouble(-y);
        result[2, 1] = _ops.FromDouble(x);
        result[2, 2] = _ops.Zero;

        return result;
    }

    private Vector<T> Add(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException("Vectors must have the same length.");

        var result = new T[a.Length];
        using var aKeep1 = new KeepAliveScope(a);
        using var bKeep1 = new KeepAliveScope(b);
        _ops.Add(a.AsSpanUnmarked(), b.AsSpanUnmarked(), result);
        return new Vector<T>(result);
    }

    private Vector<T> Negate(Vector<T> v)
    {
        var result = new T[v.Length];
        using var vKeep1 = new KeepAliveScope(v);
        _ops.Negate(v.AsSpanUnmarked(), result);
        return new Vector<T>(result);
    }

    private static double[,] Multiply(double[,] a, double[,] b)
    {
        var result = new double[3, 3];
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                double sum = 0.0;
                for (int k = 0; k < 3; k++)
                    sum += a[i, k] * b[k, j];
                result[i, j] = sum;
            }
        }
        return result;
    }

    private static Se3<T> ExpScalar(double wx, double wy, double wz, double vx, double vy, double vz)
    {
        double theta2 = wx * wx + wy * wy + wz * wz;
        double theta = Math.Sqrt(theta2);
        double aR, bR, aV, bV;
        if (theta < 1e-8)
        {
            aR = 1.0 - theta2 / 6.0;
            bR = 0.5 - theta2 / 24.0;
            aV = 0.5 - theta2 / 24.0;
            bV = 1.0 / 6.0 - theta2 / 120.0;
        }
        else
        {
            double s = Math.Sin(theta), c = Math.Cos(theta);
            aR = s / theta;
            bR = (1.0 - c) / theta2;
            aV = bR;
            bV = (theta - s) / (theta2 * theta);
        }

        double wx2 = wx * wx, wy2 = wy * wy, wz2 = wz * wz;
        double wxy = wx * wy, wxz = wx * wz, wyz = wy * wz;
        double k2_00 = -(wy2 + wz2), k2_11 = -(wx2 + wz2), k2_22 = -(wx2 + wy2);

        var rMat = new Matrix<T>(3, 3);
        double r00 = 1.0 + bR * k2_00, r01 = -aR * wz + bR * wxy, r02 = aR * wy + bR * wxz;
        double r10 = aR * wz + bR * wxy, r11 = 1.0 + bR * k2_11, r12 = -aR * wx + bR * wyz;
        double r20 = -aR * wy + bR * wxz, r21 = aR * wx + bR * wyz, r22 = 1.0 + bR * k2_22;

        double v00 = 1.0 + bV * k2_00, v01 = -aV * wz + bV * wxy, v02 = aV * wy + bV * wxz;
        double v10 = aV * wz + bV * wxy, v11 = 1.0 + bV * k2_11, v12 = -aV * wx + bV * wyz;
        double v20 = -aV * wy + bV * wxz, v21 = aV * wx + bV * wyz, v22 = 1.0 + bV * k2_22;

        double tx = v00 * vx + v01 * vy + v02 * vz;
        double ty = v10 * vx + v11 * vy + v12 * vz;
        double tz = v20 * vx + v21 * vy + v22 * vz;

        if (typeof(T) == typeof(float))
        {
            var m = (Matrix<float>)(object)rMat;
            m[0, 0] = (float)r00; m[0, 1] = (float)r01; m[0, 2] = (float)r02;
            m[1, 0] = (float)r10; m[1, 1] = (float)r11; m[1, 2] = (float)r12;
            m[2, 0] = (float)r20; m[2, 1] = (float)r21; m[2, 2] = (float)r22;
            var tVec = (Vector<T>)(object)new Vector<float>(new[] { (float)tx, (float)ty, (float)tz });
            return new Se3<T>(new So3<T>(rMat), tVec);
        }
        else
        {
            var m = (Matrix<double>)(object)rMat;
            m[0, 0] = r00; m[0, 1] = r01; m[0, 2] = r02;
            m[1, 0] = r10; m[1, 1] = r11; m[1, 2] = r12;
            m[2, 0] = r20; m[2, 1] = r21; m[2, 2] = r22;
            var tVec = (Vector<T>)(object)new Vector<double>(new[] { tx, ty, tz });
            return new Se3<T>(new So3<T>(rMat), tVec);
        }
    }

    private static Se3<T> ExpFloat(Vector<T> tangent)
    {
        var v = (Vector<float>)(object)tangent;
        return ExpScalar(v[0], v[1], v[2], v[3], v[4], v[5]);
    }

    private static Se3<T> ExpDouble(Vector<T> tangent)
    {
        var v = (Vector<double>)(object)tangent;
        return ExpScalar(v[0], v[1], v[2], v[3], v[4], v[5]);
    }

    private static void LogScalar(
        double r00, double r01, double r02,
        double r10, double r11, double r12,
        double r20, double r21, double r22,
        double tx, double ty, double tz,
        out double wx, out double wy, out double wz,
        out double vx, out double vy, out double vz)
    {
        So3Group<T>.LogScalar(r00, r01, r02, r10, r11, r12, r20, r21, r22, out wx, out wy, out wz);
        double theta2 = wx * wx + wy * wy + wz * wz;
        double theta = Math.Sqrt(theta2);
        double a = theta < 1e-8
            ? 1.0 / 12.0
            : (1.0 / theta2) - (1.0 + Math.Cos(theta)) / (2.0 * theta * Math.Sin(theta));
        double wx2 = wx * wx, wy2 = wy * wy, wz2 = wz * wz;
        double wxy = wx * wy, wxz = wx * wz, wyz = wy * wz;
        double vi00 = 1.0 - a * (wy2 + wz2), vi01 = 0.5 * wz + a * wxy, vi02 = -0.5 * wy + a * wxz;
        double vi10 = -0.5 * wz + a * wxy, vi11 = 1.0 - a * (wx2 + wz2), vi12 = 0.5 * wx + a * wyz;
        double vi20 = 0.5 * wy + a * wxz, vi21 = -0.5 * wx + a * wyz, vi22 = 1.0 - a * (wx2 + wy2);
        vx = vi00 * tx + vi01 * ty + vi02 * tz;
        vy = vi10 * tx + vi11 * ty + vi12 * tz;
        vz = vi20 * tx + vi21 * ty + vi22 * tz;
    }

    private static Vector<T> LogFloat(Se3<T> value)
    {
        var m = (Matrix<float>)(object)value.Rotation.Matrix;
        var t = (Vector<float>)(object)value.Translation;
        LogScalar(m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2], m[2, 0], m[2, 1], m[2, 2],
            t[0], t[1], t[2], out double wx, out double wy, out double wz, out double vx, out double vy, out double vz);
        return (Vector<T>)(object)new Vector<float>(new[] { (float)wx, (float)wy, (float)wz, (float)vx, (float)vy, (float)vz });
    }

    private static Vector<T> LogDouble(Se3<T> value)
    {
        var m = (Matrix<double>)(object)value.Rotation.Matrix;
        var t = (Vector<double>)(object)value.Translation;
        LogScalar(m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2], m[2, 0], m[2, 1], m[2, 2],
            t[0], t[1], t[2], out double wx, out double wy, out double wz, out double vx, out double vy, out double vz);
        return (Vector<T>)(object)new Vector<double>(new[] { wx, wy, wz, vx, vy, vz });
    }

    private static Matrix<T> AdjointFloat(Se3<T> value)
    {
        var r = (Matrix<float>)(object)value.Rotation.Matrix;
        var t = (Vector<float>)(object)value.Translation;
        var rSpan = r.AsSpan();
        var tSpan = t.AsSpan();
        float tx = tSpan[0], ty = tSpan[1], tz = tSpan[2];
        var adj = new Matrix<float>(6, 6);
        var aSpan = adj.AsWritableSpan();
        for (int j = 0; j < 3; j++)
        {
            float r0 = rSpan[j], r1 = rSpan[3 + j], r2 = rSpan[6 + j];
            aSpan[j] = r0; aSpan[6 + j] = r1; aSpan[12 + j] = r2;
            aSpan[18 + j + 3] = r0; aSpan[24 + j + 3] = r1; aSpan[30 + j + 3] = r2;
            aSpan[18 + j] = -tz * r1 + ty * r2;
            aSpan[24 + j] = tz * r0 - tx * r2;
            aSpan[30 + j] = -ty * r0 + tx * r1;
        }
        return (Matrix<T>)(object)adj;
    }

    private static Matrix<T> AdjointDouble(Se3<T> value)
    {
        var r = (Matrix<double>)(object)value.Rotation.Matrix;
        var t = (Vector<double>)(object)value.Translation;
        var rSpan = r.AsSpan();
        var tSpan = t.AsSpan();
        double tx = tSpan[0], ty = tSpan[1], tz = tSpan[2];
        var adj = new Matrix<double>(6, 6);
        var aSpan = adj.AsWritableSpan();
        for (int j = 0; j < 3; j++)
        {
            double r0 = rSpan[j], r1 = rSpan[3 + j], r2 = rSpan[6 + j];
            aSpan[j] = r0; aSpan[6 + j] = r1; aSpan[12 + j] = r2;
            aSpan[18 + j + 3] = r0; aSpan[24 + j + 3] = r1; aSpan[30 + j + 3] = r2;
            aSpan[18 + j] = -tz * r1 + ty * r2;
            aSpan[24 + j] = tz * r0 - tx * r2;
            aSpan[30 + j] = -ty * r0 + tx * r1;
        }
        return (Matrix<T>)(object)adj;
    }
}
