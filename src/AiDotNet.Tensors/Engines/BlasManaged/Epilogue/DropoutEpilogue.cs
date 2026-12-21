using System;
using System.Runtime.InteropServices;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>
/// Applies a deterministic dropout mask to C — given a uint seed, generates
/// a bit-mask per element via a per-cell xoshiro-style PRG and zeroes out
/// cells where the mask bit is 0. The dropout rate is fixed at 0.5 for now
/// (50% of elements zeroed); future refinement can parameterize the rate.
///
/// <para>
/// Determinism: same seed produces the same mask regardless of thread count
/// or call ordering. Each (row, col) cell hashes (seed, row, col) into a
/// uint and zeros the cell if the hash &amp; 1 == 0.
/// </para>
/// </summary>
internal static class DropoutEpilogue
{
    [MethodImpl(Hot)]
    public static void Apply<T>(Span<T> c, int ldc, int m, int n, uint seed)
        where T : unmanaged
    {
        if (typeof(T) == typeof(double))
        {
            if (m <= 0 || n <= 0) return;
            var cd = MemoryMarshal.Cast<T, double>(c);
            ref double cRef = ref MemoryMarshal.GetReference(cd);
            for (int i = 0; i < m; i++)
            {
                int rowOff = i * ldc;
                uint rowHash = seed ^ ((uint)i * 0x9E3779B1u);
                for (int j = 0; j < n; j++)
                {
                    // Dropped cells are assigned zero (not multiplied by it), so Inf/NaN cells drop to 0 too.
                    ref var cell = ref Unsafe.Add(ref cRef, rowOff + j);
                    cell = HashKeepBit(rowHash, (uint)j) != 0 ? cell * 2 : 0;
                }
            }
            return;
        }
        if (typeof(T) == typeof(float))
        {
            if (m <= 0 || n <= 0) return;
            var cf = MemoryMarshal.Cast<T, float>(c);
            ref float cRef = ref MemoryMarshal.GetReference(cf);
#if NET8_0_OR_GREATER
            int w = System.Numerics.Vector<float>.Count;
            bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && n >= w && System.Numerics.Vector<uint>.Count == w;
            Span<uint> laneIdx = stackalloc uint[w];
            for (int lane = 0; lane < w; lane++) laneIdx[lane] = (uint)lane;
            var vLane = new System.Numerics.Vector<uint>(laneIdx);
            var vStep = new System.Numerics.Vector<uint>((uint)w);
            var vColMul = new System.Numerics.Vector<uint>(0x85EBCA77u);
            var vMixMul = new System.Numerics.Vector<uint>(0x85EBCA6Bu);
            var vOne = System.Numerics.Vector<uint>.One;
            var vTwo = new System.Numerics.Vector<float>(2.0f);
            var vZero = System.Numerics.Vector<float>.Zero;
            for (int i = 0; i < m; i++)
            {
                int rowOff = i * ldc;
                uint rowHash = seed ^ ((uint)i * 0x9E3779B1u);
                int j = 0;
                if (useSimd)
                {
                    var vRowHash = new System.Numerics.Vector<uint>(rowHash);
                    var vCol = vLane;
                    for (; j <= n - w; j += w)
                    {
                        var h = vRowHash ^ (vCol * vColMul);
                        h ^= System.Numerics.Vector.ShiftRightLogical(h, 16);
                        h *= vMixMul;
                        h ^= System.Numerics.Vector.ShiftRightLogical(h, 13);
                        var keepMask = System.Numerics.Vector.AsVectorInt32(System.Numerics.Vector.Equals(h & vOne, vOne));
                        var vc = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref cRef, rowOff + j)),
                            System.Numerics.Vector.ConditionalSelect(keepMask, vc * vTwo, vZero));
                        vCol += vStep;
                    }
                }
                for (; j < n; j++)
                {
                    // Dropped cells are assigned zero (not multiplied by it), so Inf/NaN cells drop to 0 too.
                    ref var cell = ref Unsafe.Add(ref cRef, rowOff + j);
                    cell = HashKeepBit(rowHash, (uint)j) != 0 ? cell * 2 : 0;
                }
            }
#else
            for (int i = 0; i < m; i++)
            {
                int rowOff = i * ldc;
                uint rowHash = seed ^ ((uint)i * 0x9E3779B1u);
                for (int j = 0; j < n; j++)
                {
                    // Dropped cells are assigned zero (not multiplied by it), so Inf/NaN cells drop to 0 too.
                    ref var cell = ref Unsafe.Add(ref cRef, rowOff + j);
                    cell = HashKeepBit(rowHash, (uint)j) != 0 ? cell * 2 : 0;
                }
            }
#endif
            return;
        }
        throw new NotSupportedException($"DropoutEpilogue does not support T={typeof(T).Name}.");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint HashKeepBit(uint rowHash, uint col)
    {
        uint h = rowHash ^ (col * 0x85EBCA77u);
        h ^= h >> 16;
        h *= 0x85EBCA6Bu;
        h ^= h >> 13;
        return h & 1u;
    }
}
