using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Groups;

/// <summary>
/// Lie group operations for SO(3).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
public sealed class So3Group<T> : ILieGroup<T, So3<T>>
{
    private readonly INumericOperations<T> _ops;
    public So3Group()
    {
        _ops = MathHelper.GetNumericOperations<T>();
    }

    public So3<T> Identity => So3<T>.Identity;

    public So3<T> Compose(So3<T> a, So3<T> b)
        => new So3<T>((Matrix<T>)a.Matrix.Multiply(b.Matrix));

    public So3<T> Inverse(So3<T> value)
        => new So3<T>(value.Matrix.Transpose());

    public So3<T> Exp(Vector<T> tangent)
    {
        if (tangent.Length != 3)
            throw new ArgumentException("SO(3) tangent vectors must be length 3.");

        if (typeof(T) == typeof(float)) return ExpFloat(tangent);
        if (typeof(T) == typeof(double)) return ExpDouble(tangent);

        double wx = Convert.ToDouble(tangent[0]);
        double wy = Convert.ToDouble(tangent[1]);
        double wz = Convert.ToDouble(tangent[2]);

        double theta = Math.Sqrt(wx * wx + wy * wy + wz * wz);
        double a;
        double b;

        if (theta < 1e-8)
        {
            a = 1.0 - theta * theta / 6.0;
            b = 0.5 - theta * theta / 24.0;
        }
        else
        {
            a = Math.Sin(theta) / theta;
            b = (1.0 - Math.Cos(theta)) / (theta * theta);
        }

        double[,] k = new double[3, 3]
        {
            { 0.0, -wz,  wy },
            {  wz, 0.0, -wx },
            { -wy,  wx, 0.0 }
        };

        double[,] k2 = Multiply(k, k);
        double[,] r = new double[3, 3];

        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                double identity = i == j ? 1.0 : 0.0;
                r[i, j] = identity + a * k[i, j] + b * k2[i, j];
            }
        }

        var result = new Matrix<T>(3, 3);
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                result[i, j] = _ops.FromDouble(r[i, j]);
            }
        }

        return new So3<T>(result);
    }

    public Vector<T> Log(So3<T> value)
    {
        if (typeof(T) == typeof(float)) return LogFloat(value);
        if (typeof(T) == typeof(double)) return LogDouble(value);

        double r00 = Convert.ToDouble(value.Matrix[0, 0]);
        double r11 = Convert.ToDouble(value.Matrix[1, 1]);
        double r22 = Convert.ToDouble(value.Matrix[2, 2]);
        double trace = r00 + r11 + r22;
        double cosTheta = (trace - 1.0) / 2.0;
        cosTheta = Math.Max(-1.0, Math.Min(1.0, cosTheta));
        double theta = Math.Acos(cosTheta);

        if (theta < 1e-8)
        {
            return new Vector<T>(new[]
            {
                _ops.Zero,
                _ops.Zero,
                _ops.Zero
            });
        }

        // Handle θ near π where sin(θ) approaches 0
        if (theta > Math.PI - 1e-6)
        {
            // For θ ≈ π, extract axis from diagonal of (R + I)/2
            // The axis is the eigenvector with eigenvalue 1
            double rx = Math.Sqrt(Math.Max(0.0, (r00 + 1.0) / 2.0));
            double ry = Math.Sqrt(Math.Max(0.0, (r11 + 1.0) / 2.0));
            double rz = Math.Sqrt(Math.Max(0.0, (r22 + 1.0) / 2.0));

            // Determine signs from off-diagonal elements
            if (Convert.ToDouble(value.Matrix[0, 1]) + Convert.ToDouble(value.Matrix[1, 0]) < 0) ry = -ry;
            if (Convert.ToDouble(value.Matrix[0, 2]) + Convert.ToDouble(value.Matrix[2, 0]) < 0) rz = -rz;

            return new Vector<T>(new[]
            {
                _ops.FromDouble(rx * theta),
                _ops.FromDouble(ry * theta),
                _ops.FromDouble(rz * theta)
            });
        }

        double factor = theta / (2.0 * Math.Sin(theta));
        double wx = factor * (Convert.ToDouble(value.Matrix[2, 1]) - Convert.ToDouble(value.Matrix[1, 2]));
        double wy = factor * (Convert.ToDouble(value.Matrix[0, 2]) - Convert.ToDouble(value.Matrix[2, 0]));
        double wz = factor * (Convert.ToDouble(value.Matrix[1, 0]) - Convert.ToDouble(value.Matrix[0, 1]));

        return new Vector<T>(new[]
        {
            _ops.FromDouble(wx),
            _ops.FromDouble(wy),
            _ops.FromDouble(wz)
        });
    }

    public Matrix<T> Adjoint(So3<T> value)
        => value.Matrix;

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

    private static So3<T> ExpScalar(double wx, double wy, double wz)
    {
        double theta2 = wx * wx + wy * wy + wz * wz;
        double theta = Math.Sqrt(theta2);
        double a, b;
        if (theta < 1e-8)
        {
            a = 1.0 - theta2 / 6.0;
            b = 0.5 - theta2 / 24.0;
        }
        else
        {
            a = Math.Sin(theta) / theta;
            b = (1.0 - Math.Cos(theta)) / theta2;
        }
        // K = [0, -wz, wy; wz, 0, -wx; -wy, wx, 0]
        // K^2 = [-(wy^2+wz^2), wx*wy, wx*wz; wx*wy, -(wx^2+wz^2), wy*wz; wx*wz, wy*wz, -(wx^2+wy^2)]
        double wx2 = wx * wx, wy2 = wy * wy, wz2 = wz * wz;
        double wxy = wx * wy, wxz = wx * wz, wyz = wy * wz;
        double r00 = 1.0 - b * (wy2 + wz2);
        double r01 = -a * wz + b * wxy;
        double r02 = a * wy + b * wxz;
        double r10 = a * wz + b * wxy;
        double r11 = 1.0 - b * (wx2 + wz2);
        double r12 = -a * wx + b * wyz;
        double r20 = -a * wy + b * wxz;
        double r21 = a * wx + b * wyz;
        double r22 = 1.0 - b * (wx2 + wy2);

        var result = new Matrix<T>(3, 3);
        if (typeof(T) == typeof(float))
        {
            var m = (Matrix<float>)(object)result;
            m[0, 0] = (float)r00; m[0, 1] = (float)r01; m[0, 2] = (float)r02;
            m[1, 0] = (float)r10; m[1, 1] = (float)r11; m[1, 2] = (float)r12;
            m[2, 0] = (float)r20; m[2, 1] = (float)r21; m[2, 2] = (float)r22;
        }
        else
        {
            var m = (Matrix<double>)(object)result;
            m[0, 0] = r00; m[0, 1] = r01; m[0, 2] = r02;
            m[1, 0] = r10; m[1, 1] = r11; m[1, 2] = r12;
            m[2, 0] = r20; m[2, 1] = r21; m[2, 2] = r22;
        }
        return new So3<T>(result);
    }

    private static So3<T> ExpFloat(Vector<T> tangent)
    {
        var v = (Vector<float>)(object)tangent;
        return ExpScalar(v[0], v[1], v[2]);
    }

    private static So3<T> ExpDouble(Vector<T> tangent)
    {
        var v = (Vector<double>)(object)tangent;
        return ExpScalar(v[0], v[1], v[2]);
    }

    private static Vector<T> LogFloat(So3<T> value)
    {
        var m = (Matrix<float>)(object)value.Matrix;
        LogScalar(m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2], m[2, 0], m[2, 1], m[2, 2],
            out double wx, out double wy, out double wz);
        return (Vector<T>)(object)new Vector<float>(new[] { (float)wx, (float)wy, (float)wz });
    }

    private static Vector<T> LogDouble(So3<T> value)
    {
        var m = (Matrix<double>)(object)value.Matrix;
        LogScalar(m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2], m[2, 0], m[2, 1], m[2, 2],
            out double wx, out double wy, out double wz);
        return (Vector<T>)(object)new Vector<double>(new[] { wx, wy, wz });
    }

    internal static void LogScalar(
        double r00, double r01, double r02,
        double r10, double r11, double r12,
        double r20, double r21, double r22,
        out double wx, out double wy, out double wz)
    {
        double trace = r00 + r11 + r22;
        double cosTheta = Math.Max(-1.0, Math.Min(1.0, (trace - 1.0) * 0.5));
        double theta = Math.Acos(cosTheta);
        if (theta < 1e-8) { wx = wy = wz = 0.0; return; }
        if (theta > Math.PI - 1e-6)
        {
            double rx = Math.Sqrt(Math.Max(0.0, (r00 + 1.0) * 0.5));
            double ry = Math.Sqrt(Math.Max(0.0, (r11 + 1.0) * 0.5));
            double rz = Math.Sqrt(Math.Max(0.0, (r22 + 1.0) * 0.5));
            if (r01 + r10 < 0.0) ry = -ry;
            if (r02 + r20 < 0.0) rz = -rz;
            wx = rx * theta; wy = ry * theta; wz = rz * theta;
            return;
        }
        double factor = theta / (2.0 * Math.Sin(theta));
        wx = factor * (r21 - r12);
        wy = factor * (r02 - r20);
        wz = factor * (r10 - r01);
    }
}
