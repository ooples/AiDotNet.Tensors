using System;
using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>
/// Adds a bias vector to each row of the C output matrix.
/// <c>C[i, j] += bias[j]</c> for all (i, j) in [0, m) × [0, n).
/// </summary>
internal static class BiasEpilogue
{
    [MethodImpl(Hot)]
    public static void Apply<T>(Span<T> c, int ldc, int m, int n, ReadOnlySpan<T> bias)
        where T : unmanaged
    {
        if (bias.Length < n)
            throw new ArgumentException($"bias length ({bias.Length}) less than n ({n}).", nameof(bias));

        if (typeof(T) == typeof(double))
        {
            if (m <= 0 || n <= 0) return;
            var cd = MemoryMarshal.Cast<T, double>(c);
            var bd = MemoryMarshal.Cast<T, double>(bias);
            ref double cRef = ref MemoryMarshal.GetReference(cd);
            ref double bRef = ref MemoryMarshal.GetReference(bd);
            int w = System.Numerics.Vector<double>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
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
                        var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vc + vb);
                    }
                }
#endif
                for (; j < n; j++)
                    Unsafe.Add(ref cRef, rowOff + j) += Unsafe.Add(ref bRef, j);
            }
            return;
        }
        if (typeof(T) == typeof(float))
        {
            if (m <= 0 || n <= 0) return;
            var cf = MemoryMarshal.Cast<T, float>(c);
            var bf = MemoryMarshal.Cast<T, float>(bias);
            ref float cRef = ref MemoryMarshal.GetReference(cf);
            ref float bRef = ref MemoryMarshal.GetReference(bf);
            int w = System.Numerics.Vector<float>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w;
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
                        var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)), vc + vb);
                    }
                }
#endif
                for (; j < n; j++)
                    Unsafe.Add(ref cRef, rowOff + j) += Unsafe.Add(ref bRef, j);
            }
            return;
        }
        throw new NotSupportedException($"BiasEpilogue does not support T={typeof(T).Name}.");
    }
}
