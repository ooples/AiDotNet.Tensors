// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Threading;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// A typed process-wide option with a deprecated environment variable as its fallback, the library's configuration
/// convention: once the option is set it always wins; before that the variable, when it is set, decides (and warns
/// once that it is deprecated); with neither, the option's default applies.
/// </summary>
/// <remarks>
/// Reading is cheap: an option read once (<c>readEveryTime: false</c>) resolves on first use and then costs one
/// volatile read, and setting it replaces the resolved value, so code that reads the option where it is used (not a
/// copy cached in a static) sees a later set at once. The few switches that genuinely act only once (a file pinned
/// at startup, a backend order an engine was built from) read through <see cref="Consume"/>; a set after that
/// warns that the new value cannot take effect.
/// </remarks>
/// <typeparam name="T">The option's type.</typeparam>
internal sealed class LegacyEnvironmentOption<T>
{
    private sealed class Box
    {
        internal readonly T Value;
        internal Box(T value) => Value = value;
    }

    private readonly string _variable;
    private readonly string _replacement;
    private readonly Box _default;
    private readonly Func<string, T> _parse;
    private readonly bool _readEveryTime;
    private Box? _set;
    private Box? _resolved;    // read-once options: the value in effect, once known (the set value or the reading)
    private int _warned;
    private int _warnings;
    private string? _consumedBy;   // what consumed the value (see Consume), null until then
    private int _lateSetWarned;
    private int _lateSetWarnings;

    /// <param name="variable">The deprecated environment variable.</param>
    /// <param name="replacement">The typed option that replaces it, as the warning names it (<c>Class.Property</c>).</param>
    /// <param name="defaultValue">The value when neither the option nor the variable is set.</param>
    /// <param name="parse">The variable's value (non-empty) as the option's value, as the variable was read before.</param>
    /// <param name="readEveryTime">
    /// Reads the variable on every use (as the code it replaces did, so a variable changed mid-process still applies);
    /// otherwise reads it once, for a switch the code read once at type initialization.
    /// </param>
    internal LegacyEnvironmentOption(string variable, string replacement, T defaultValue, Func<string, T> parse,
        bool readEveryTime)
    {
        _variable = variable;
        _replacement = replacement;
        _default = new Box(defaultValue);
        _parse = parse;
        _readEveryTime = readEveryTime;
    }

    /// <summary>The deprecated environment variable.</summary>
    internal string Variable => _variable;

    /// <summary>The typed option that replaces the variable, <c>Class.Property</c>.</summary>
    internal string Replacement => _replacement;

    /// <summary>The variable's (non-empty) text as the option's value.</summary>
    internal T Parse(string value) => _parse(value);

    /// <summary>The value when neither the option nor the variable is set.</summary>
    internal T Default => _default.Value;

    /// <summary>Whether the variable is read on every use rather than once.</summary>
    internal bool ReadsEveryTime => _readEveryTime;

    /// <summary>The value in effect: the option once set, else the deprecated variable when set, else the default.</summary>
    internal T Value
    {
        get
        {
            var resolved = Volatile.Read(ref _resolved);
            if (resolved is not null) return resolved.Value;
            return Resolve().Value;
        }
    }

    // A facade can provide a different default without overwriting explicit typed or
    // legacy settings, even when the user explicitly chose the library's default.
    internal T ValueWithDefault(T fallback)
    {
        var box = Volatile.Read(ref _resolved) ?? Resolve();
        return ReferenceEquals(box, _default) ? fallback : box.Value;
    }

    private Box Resolve()
    {
        var set = Volatile.Read(ref _set);
        if (set is not null) return set;
        var legacy = ReadLegacy();
        if (!_readEveryTime)
        {
            // A set that raced this reading wins: publish the reading only if the option is still unset.
            var box = legacy ?? _default;
            if (Interlocked.CompareExchange(ref _resolved, box, null) is { } won) return won;
            set = Volatile.Read(ref _set);
            if (set is not null)
            {
                Volatile.Write(ref _resolved, set);
                return set;
            }
            return box;
        }
        return legacy ?? _default;
    }

    /// <summary>Whether the typed option has been set (then the variable is never read).</summary>
    internal bool IsSet => Volatile.Read(ref _set) is not null;

    /// <summary>Sets the typed option; it wins over the variable from now on, and reads see it at once.</summary>
    internal void Set(T value)
    {
        var box = new Box(value);
        Volatile.Write(ref _set, box);
        if (!_readEveryTime) Volatile.Write(ref _resolved, box);
        WarnIfConsumed(value);
    }

    /// <summary>Clears the typed option, so the variable (or the default) decides again.</summary>
    internal void Clear()
    {
        Volatile.Write(ref _set, null);
        Volatile.Write(ref _resolved, null);
    }

    /// <summary>
    /// For internal test hooks that override the option: sets it, or clears it when <paramref name="value"/> is what
    /// the option would be unset, so a hook saved and restored around a test leaves the option as it found it
    /// (unset), not permanently set to the value it happened to read.
    /// </summary>
    internal void SetOrClear(T value)
    {
        Volatile.Write(ref _set, null);
        Volatile.Write(ref _resolved, null);
        if (!EqualityComparer<T>.Default.Equals(value, Value)) Set(value);
    }

    /// <summary>
    /// Reads the value for something that acts on it once (a file pinned at startup, an engine built from it): a set
    /// after this warns that the new value does not reach <paramref name="consumer"/>. Document that on the option.
    /// </summary>
    internal T Consume(string consumer)
    {
        Volatile.Write(ref _consumedBy, consumer);
        return Value;
    }

    /// <summary>Whether <see cref="Consume"/> has read the value.</summary>
    internal bool IsConsumed => Volatile.Read(ref _consumedBy) is not null;

    /// <summary>Warnings written because the option was set after it was consumed (tests).</summary>
    internal int LateSetWarningCount => Volatile.Read(ref _lateSetWarnings);

    private void WarnIfConsumed(T value)
    {
        string? consumer = Volatile.Read(ref _consumedBy);
        if (consumer is null || Interlocked.Exchange(ref _lateSetWarned, 1) != 0) return;
        Interlocked.Increment(ref _lateSetWarnings);
        System.Diagnostics.Trace.TraceWarning(
            $"{_replacement} was set after {consumer} had already taken its value; the new value does not apply to it. "
            + $"Set {_replacement} before then.");
    }

    /// <summary>Deprecation warnings written for the variable (at most one per process, until a test reset).</summary>
    internal int WarningCount => Volatile.Read(ref _warnings);

    /// <summary>
    /// The variable's text as it is now, without parsing or warning: for code that must tell whether the variable is
    /// present or validate it (a misspelling that fails loudly). Never log it: it may be a secret.
    /// </summary>
    internal string? RawLegacyText => Environment.GetEnvironmentVariable(_variable);

    /// <summary>Tests: forget the variable's cached reading and its warning, keeping a set value.</summary>
    internal void ForgetLegacyReadingForTests()
    {
        if (Volatile.Read(ref _set) is null) Volatile.Write(ref _resolved, null);
        Volatile.Write(ref _warned, 0);
        Volatile.Write(ref _warnings, 0);
    }

    /// <summary>Tests: unset, and forget the variable's cached reading, its warning and any consumption.</summary>
    internal void ResetForTests()
    {
        Volatile.Write(ref _set, null);
        Volatile.Write(ref _resolved, null);
        Volatile.Write(ref _warned, 0);
        Volatile.Write(ref _warnings, 0);
        Volatile.Write(ref _consumedBy, null);
        Volatile.Write(ref _lateSetWarned, 0);
        Volatile.Write(ref _lateSetWarnings, 0);
    }

    private Box? ReadLegacy()
    {
        string? raw = Environment.GetEnvironmentVariable(_variable);
        if (string.IsNullOrWhiteSpace(raw)) return null;
        if (Interlocked.Exchange(ref _warned, 1) == 0)
        {
            Interlocked.Increment(ref _warnings);
            // Names the variable only, never its value: some of these carry secrets (license keys, credentials).
            System.Diagnostics.Trace.TraceWarning(
                $"{_variable} is deprecated and will be removed: set {_replacement} instead, which wins over it once set.");
        }
        return new Box(_parse(raw!.Trim()));
    }
}

/// <summary>Parsers that read a deprecated switch exactly as the code it replaces did.</summary>
internal static class LegacyEnvironmentParse
{
    /// <summary>On unless the variable is <c>0</c> (the switches that were read as <c>!= "0"</c>).</summary>
    internal static bool OnUnlessZero(string value) => value != "0";

    /// <summary>On only when the variable is <c>1</c> (the switches that were read as <c>== "1"</c>).</summary>
    internal static bool OnlyIfOne(string value) => value == "1";

    /// <summary>The variable's text as it is (a path).</summary>
    internal static string? Text(string value) => value;

    internal static LegacyEnvironmentOption<bool> DefaultOn(string variable, string replacement, bool readEveryTime)
        => new(variable, replacement, true, OnUnlessZero, readEveryTime);

    internal static LegacyEnvironmentOption<bool> DefaultOff(string variable, string replacement, bool readEveryTime)
        => new(variable, replacement, false, OnlyIfOne, readEveryTime);

    internal static LegacyEnvironmentOption<string?> Path(string variable, string replacement, bool readEveryTime)
        => new(variable, replacement, null, Text, readEveryTime);
}

/// <summary>Variables that were removed: read only to warn that they no longer have an effect.</summary>
internal static class RemovedEnvironmentVariables
{
    /// <summary>Whether the removed variable is set (to anything).</summary>
    internal static bool IsSet(string variable) => !string.IsNullOrEmpty(Environment.GetEnvironmentVariable(variable));
}
