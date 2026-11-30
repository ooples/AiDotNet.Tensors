using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

/// <summary>
/// Resolves the CUDA host-wait policy (<see cref="GpuHostWaitPolicy"/>) shared by the production backend, legacy
/// cuBLAS/cuDNN context, and standalone direct-PTX runtime: the context scheduling flag a context is created with and
/// the way stream waits block. The typed <see cref="GpuHostWaitOptions.Policy"/> decides it. The deprecated
/// <c>AIDOTNET_CUDA_CONTEXT_SCHEDULING</c> environment variable is honored, with a warning, only while the typed policy
/// has never been set. The default, <see cref="GpuHostWaitPolicy.PollThenBlock"/>, keeps <c>CU_CTX_SCHED_SPIN</c> for
/// latency-sensitive dispatch and has stream waits block once they outlast a short poll.
/// </summary>
internal static class CudaContextScheduling
{
    internal const string EnvironmentVariable = "AIDOTNET_CUDA_CONTEXT_SCHEDULING";
    internal const uint Auto = 0u;
    internal const uint Spin = 1u;
    internal const uint Yield = 2u;
    internal const uint Blocking = 4u;

    /// <summary>
    /// The scheduling flag a new context is created with (<see cref="EffectivePolicy"/>). A misspelled deprecated
    /// environment value, when it is the one that decides, throws: a caller error, not a missing device.
    /// </summary>
    // The policy whose flag the first CUDA context was created with (-1: no context yet).
    // Every distinct scheduling flag a context was created with, as a bit set (bit = the flag value), so a policy set
    // A, then B, then A again is still reported against the contexts created under B.
    private static int s_contextFlagsUsed;
    private static int s_policyChangeWarned;

    internal static uint ResolveContextFlags()
    {
        uint flags = Flags(ResolveContextPolicy());
        int bit = 1 << (int)(flags & 0x7);
        int seen;
        do { seen = System.Threading.Volatile.Read(ref s_contextFlagsUsed); }
        while ((seen & bit) == 0 && System.Threading.Interlocked.CompareExchange(ref s_contextFlagsUsed, seen | bit, seen) != seen);
        return flags;
    }

    /// <summary>
    /// Called when <see cref="GpuHostWaitOptions.Policy"/> is set: a context that already exists keeps the scheduling
    /// flag it was created with, which is reported once rather than ignored silently.
    /// </summary>
    internal static void NotePolicySet(GpuHostWaitPolicy policy)
    {
        int used = System.Threading.Volatile.Read(ref s_contextFlagsUsed);
        int other = used & ~(1 << (int)(Flags(policy) & 0x7));
        if (other == 0) return;
        if (System.Threading.Interlocked.Exchange(ref s_policyChangeWarned, 1) == 0)
            System.Diagnostics.Trace.TraceWarning(
                $"{nameof(GpuHostWaitOptions)}.{nameof(GpuHostWaitOptions.Policy)} was set to {policy} after CUDA contexts were "
                + $"created with another scheduling flag; existing contexts keep theirs. Stream "
                + "waits use the new policy; set it before the first GPU engine to change the flag too.");
    }

    private static GpuHostWaitPolicy ResolveContextPolicy()
    {
        if (!GpuHostWaitOptions.IsPolicySet)
        {
            string? value = GpuHostWaitOptions.PolicyOption.RawLegacyText;
            if (!string.IsNullOrWhiteSpace(value)) _ = ParseLegacy(value!);   // throws on a misspelling
        }
        return EffectivePolicy;
    }

    /// <summary>The context scheduling flag a deprecated environment value names (empty: the default policy's).</summary>
    internal static uint Resolve(string? value) => Flags(ResolvePolicy(value));

    /// <summary>The policy a deprecated environment value names (empty: the default policy).</summary>
    internal static GpuHostWaitPolicy ResolvePolicy(string? value)
        => string.IsNullOrWhiteSpace(value) ? GpuHostWaitPolicy.PollThenBlock : ParseLegacy(value!);

    private static GpuHostWaitPolicy ParseLegacy(string value) => value.Trim().ToLowerInvariant() switch
    {
        "spin" => GpuHostWaitPolicy.Spin,
        "auto" => GpuHostWaitPolicy.Auto,
        "yield" => GpuHostWaitPolicy.Yield,
        "blocking" => GpuHostWaitPolicy.BlockingSync,
        "poll-then-block" or "pollthenblock" => GpuHostWaitPolicy.PollThenBlock,
        _ => throw new InvalidOperationException(
            $"{EnvironmentVariable} must be one of: spin, auto, yield, blocking, poll-then-block. It is deprecated: "
            + $"set {nameof(GpuHostWaitOptions)}.{nameof(GpuHostWaitOptions.Policy)} instead.")
    };

    /// <summary>The <c>CU_CTX_SCHED_*</c> flag a policy creates its context with.</summary>
    internal static uint Flags(GpuHostWaitPolicy policy) => policy switch
    {
        GpuHostWaitPolicy.Yield => Yield,
        GpuHostWaitPolicy.BlockingSync => Blocking,
        GpuHostWaitPolicy.Auto => Auto,
        // PollThenBlock spins in the driver's own short waits; its stream waits block once the poll window has passed.
        _ => Spin,
    };

    /// <summary>The policy a deprecated environment value names, or null when it names none.</summary>
    internal static GpuHostWaitPolicy? TryParseLegacy(string value)
    {
        try { return ParseLegacy(value); }
        catch (InvalidOperationException) { return null; }
    }

    /// <summary>
    /// The policy in effect: <see cref="GpuHostWaitOptions.Policy"/> (once set, else the deprecated environment
    /// variable's when it names one, else the default).
    /// </summary>
    internal static GpuHostWaitPolicy EffectivePolicy => GpuHostWaitOptions.Policy;

    /// <summary>Tests: forgets the environment variable's cached reading and the warning.</summary>
    internal static void ResetEnvironmentCacheForTests() => GpuHostWaitOptions.PolicyOption.ForgetLegacyReadingForTests();

    internal static string Describe(uint flags) => flags switch
    {
        Auto => "auto",
        Spin => "spin",
        Yield => "yield",
        Blocking => "blocking",
        _ => $"unknown({flags})"
    };
}
