using System;
using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>
/// Multiplies every cell of C by a scalar: <c>C[i, j] *= scale</c>.
/// </summary>
internal static class OutputScaleEpilogue
{
    [MethodImpl(Hot)]
    public static void Apply<T>(Span<T> c, int ldc, int m, int n, T scale)
        where T : unmanaged
    {
        if (typeof(T) == typeof(double))
        {
            if (m <= 0 || n <= 0) return;
            var cd = MemoryMarshal.Cast<T, double>(c);
            double s = Unsafe.As<T, double>(ref scale);
            ref double cRef = ref MemoryMarshal.GetReference(cd);
            int w = System.Numerics.Vector<double>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
            var vs = new System.Numerics.Vector<double>(s);
            for (int i = 0; i < m; i++)
            {
                int rowOff = i * ldc;
                int j = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    for (; j <= n - w; j += w)
                    {
                        var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vc * vs);
                    }
                }
#endif
                for (; j < n; j++)
                    Unsafe.Add(ref cRef, rowOff + j) *= s;
            }
            return;
        }
        if (typeof(T) == typeof(float))
        {
            if (m <= 0 || n <= 0) return;
            var cf = MemoryMarshal.Cast<T, float>(c);
            float s = Unsafe.As<T, float>(ref scale);
            ref float cRef = ref MemoryMarshal.GetReference(cf);
            int w = System.Numerics.Vector<float>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
            var vs = new System.Numerics.Vector<float>(s);
            for (int i = 0; i < m; i++)
            {
                int rowOff = i * ldc;
                int j = 0;
#if NET5_0_OR_GREATER
                if (useSimd)
                {
                    for (; j <= n - w; j += w)
                    {
                        var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vc * vs);
                    }
                }
#endif
                for (; j < n; j++)
                    Unsafe.Add(ref cRef, rowOff + j) *= s;
            }
            return;
        }
        throw new NotSupportedException($"OutputScaleEpilogue does not support T={typeof(T).Name}.");
    }
}
