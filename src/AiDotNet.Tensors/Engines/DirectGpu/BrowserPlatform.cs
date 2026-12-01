// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Whether this process runs in a browser (WebAssembly), where no synchronous GPU backend may be created (#1811). The
/// engine's backend factories ask here rather than <c>OperatingSystem.IsBrowser()</c> so a test can run their browser
/// branch on the desktop.
/// </summary>
internal static class BrowserPlatform
{
    private static readonly AsyncLocal<bool?> s_override = new();

    internal static bool IsBrowser
    {
        get
        {
            if (s_override.Value is { } forced) return forced;
#if NET5_0_OR_GREATER
            return System.OperatingSystem.IsBrowser();
#else
            return false;
#endif
        }
    }

    /// <summary>Treats the current async flow as a browser (or not) until the returned scope is disposed.</summary>
    internal static Scope OverrideForTests(bool isBrowser)
    {
        var previous = s_override.Value;
        s_override.Value = isBrowser;
        return new Scope(previous);
    }

    internal readonly struct Scope : System.IDisposable
    {
        private readonly bool? _previous;
        internal Scope(bool? previous) => _previous = previous;
        public void Dispose() => s_override.Value = _previous;
    }
}
