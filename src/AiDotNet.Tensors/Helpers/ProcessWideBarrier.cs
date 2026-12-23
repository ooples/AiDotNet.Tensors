namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Makes every thread's earlier writes visible to all others. It interrupts all cores, so it belongs on a rare path whose
/// counterpart is hot: the hot side then needs no fence of its own.
/// </summary>
internal static class ProcessWideBarrier
{
#if NETFRAMEWORK
    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    private static extern void FlushProcessWriteBuffers();

    internal static void Flush() => FlushProcessWriteBuffers();
#elif NET5_0_OR_GREATER
    internal static void Flush() => System.Threading.Interlocked.MemoryBarrierProcessWide();
#else
    // .NET Standard 2.0 has none; its hot side fences instead (VectorBase.NoteDerivedCacheWrite).
    internal static void Flush() => System.Threading.Interlocked.MemoryBarrier();
#endif
}
