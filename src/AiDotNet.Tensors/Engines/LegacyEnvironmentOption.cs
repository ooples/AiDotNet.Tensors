// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// A typed process-wide option with a deprecated environment variable as its fallback, the library's configuration
/// convention: once the option is set it always wins; before that the variable, when it is set, decides (and warns
/// once that it is deprecated); with neither, the option's default applies.
/// </summary>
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
    private readonly T _default;
    private readonly Func<string, T> _parse;
    private readonly bool _readEveryTime;
    private Box? _set;
    private Box? _legacy;      // the variable's value as last read (_default when unset)
    private int _legacyRead;   // 0: not read yet
    private int _warned;
    private int _warnings;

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
        _default = defaultValue;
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
    internal T Default => _default;

    /// <summary>The value in effect: the option once set, else the deprecated variable when set, else the default.</summary>
    internal T Value
    {
        get
        {
            var set = Volatile.Read(ref _set);
            if (set is not null) return set.Value;
            Box? legacy;
            if (_readEveryTime || Volatile.Read(ref _legacyRead) == 0)
            {
                legacy = ReadLegacy();
                Volatile.Write(ref _legacy, legacy);
                Volatile.Write(ref _legacyRead, 1);
            }
            else
            {
                legacy = Volatile.Read(ref _legacy);
            }
            return legacy is null ? _default : legacy.Value;
        }
    }

    /// <summary>Whether the typed option has been set (then the variable is never read).</summary>
    internal bool IsSet => Volatile.Read(ref _set) is not null;

    /// <summary>Sets the typed option; it wins over the variable from now on.</summary>
    internal void Set(T value) => Volatile.Write(ref _set, new Box(value));

    /// <summary>Clears the typed option, so the variable (or the default) decides again.</summary>
    internal void Clear() => Volatile.Write(ref _set, null);

    /// <summary>Deprecation warnings written for the variable (at most one per process, until a test reset).</summary>
    internal int WarningCount => Volatile.Read(ref _warnings);

    /// <summary>
    /// The variable's text as it is now, without parsing or warning: for code that must tell whether the variable is
    /// present or validate it (a misspelling that fails loudly). Never log it: it may be a secret.
    /// </summary>
    internal string? RawLegacyText => Environment.GetEnvironmentVariable(_variable);

    /// <summary>Tests: unset, and forget the variable's cached reading and its warning.</summary>
    internal void ResetForTests()
    {
        Volatile.Write(ref _set, null);
        Volatile.Write(ref _legacy, null);
        Volatile.Write(ref _legacyRead, 0);
        Volatile.Write(ref _warned, 0);
        Volatile.Write(ref _warnings, 0);
    }

    private Box? ReadLegacy()
    {
        string? raw = Environment.GetEnvironmentVariable(_variable);
        if (string.IsNullOrWhiteSpace(raw)) return null;
        if (Interlocked.Exchange(ref _warned, 1) == 0)
        {
            Interlocked.Increment(ref _warnings);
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
