#if NET5_0_OR_GREATER
// Net-core only: it drives an external Python process (ProcessStartInfo.ArgumentList) to benchmark
// against PyTorch. The CI parity lanes run net10.0.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.Json;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Tests.Parity;

/// <summary>
/// Runs one head-to-head case (issue #1057): the PyTorch side through
/// <c>tools/parity/run_torch_network.py</c>, then the same network on Tensors from the bytes it wrote.
/// </summary>
internal static class HeadToHeadNetworkHarness
{
    /// <summary>
    /// What a ratio means; baselines and PyTorch results recorded under another protocol are refused.
    /// 1: eager on both sides, synchronised at every phase boundary.
    /// 2: each side at its best, the fastest of every execution mode it offers, timed as whole steps with one
    ///    synchronisation per step (PyTorch: eager, channels_last, whole-step CUDA graph, every torch.compile mode
    ///    and, on the CPU, every thread count; Tensors: eager and the compiled training plan).
    /// </summary>
    internal const int Protocol = 2;

    internal sealed record PhaseStats(double MedianMs, double IqrMs, double MinMs, int Samples);

    /// <summary>One execution mode of one side: "ok" (agreed with the reference loss curve), "rejected" or "failed".</summary>
    internal sealed record ModeResult(string Name, string Status, string? Reason, PhaseStats? Step);

    /// <summary>
    /// One side of a case. <see cref="Phases"/> is the eager, phase-synchronised breakdown (reported);
    /// <see cref="Best"/> is the fastest whole step over every mode that agreed with the reference losses (gated).
    /// </summary>
    internal sealed record SideResult(
        string Framework,
        string Version,
        IReadOnlyDictionary<string, PhaseStats> Phases,
        IReadOnlyList<double> Losses,
        string BestMode,
        PhaseStats Best,
        IReadOnlyList<ModeResult> Modes);

    internal sealed record CaseResult(
        string Network,
        string Device,
        string MachineKey,
        SideResult Torch,
        SideResult Tensors,
        IReadOnlyList<double> RoundStepRatios)
    {
        /// <summary>A single round: its one paired ratio is our fastest step over theirs.</summary>
        public CaseResult(string network, string device, string machineKey, SideResult torch, SideResult tensors)
            : this(network, device, machineKey, torch, tensors, new[] { tensors.Best.MinMs / torch.Best.MinMs })
        {
        }

        /// <summary>
        /// The gated ratio: the median over rounds of each round's paired ratio (our fastest step over theirs, each
        /// side at its best, both measured in that round). Each side's minimum is its cost with the least
        /// interference (across five process launches of the MLP case on one machine the min/min ratio moved
        /// 3.21-3.41x, the ratio of medians 2.99-3.65x); pairing the two minimums of one round compares windows that
        /// are adjacent in time, and the median over rounds drops a round that neighbour load hit on one side only.
        /// </summary>
        /// <remarks>
        /// The unpaired ratio of each side's minimum over every round (<see cref="UnpairedMinRatio"/>) pairs one
        /// side's single quiet window with the other side's ordinary ones. On the shared CUDA host it read 1.475x
        /// (median/median 0.991x) for cnn-fp16 on the RTX 3090 in run 48004000634 and 0.913x (median/median 1.923x)
        /// on the RTX 3080 the next night (run 48246348021); on a hosted CPU runner it read 1.054x for cnn with a
        /// median/median of 0.978x (run 48008078761). Two statistics of the same runs disagreeing by 50-100% is
        /// interference, not the code.
        /// </remarks>
        public double StepRatio => MedianOf(RoundStepRatios);

        /// <summary>Each side's fastest step over every round, unpaired: reported alongside, not gated.</summary>
        public double UnpairedMinRatio => Tensors.Best.MinMs / Torch.Best.MinMs;

        /// <summary>The ratio of median steps: reported alongside, not gated.</summary>
        public double MedianStepRatio => Tensors.Best.MedianMs / Torch.Best.MedianMs;

        /// <summary>Each side's IQR over its median, combined: how noisy this run was.</summary>
        public double NoiseBand
        {
            get
            {
                var a = Tensors.Best;
                var b = Torch.Best;
                return Math.Sqrt(Math.Pow(a.IqrMs / a.MedianMs, 2) + Math.Pow(b.IqrMs / b.MedianMs, 2));
            }
        }
    }

    internal static double MedianOf(IEnumerable<double> values)
    {
        var o = values.OrderBy(v => v).ToList();
        if (o.Count == 0) throw new ArgumentException("A median needs at least one value.", nameof(values));
        return o.Count % 2 == 1 ? o[o.Count / 2] : (o[o.Count / 2 - 1] + o[o.Count / 2]) / 2.0;
    }

    /// <summary>
    /// Why <paramref name="ours"/> is not the same training run as <paramref name="reference"/>, or null when it
    /// is. The first loss sees identical weights and data, so only the reduction order differs; later steps
    /// compound that through SGD, so their tolerance is looser.
    /// </summary>
    internal static string? LossMismatch(IReadOnlyList<double> ours, IReadOnlyList<double> reference,
        double firstTolerance = 1e-4, double laterTolerance = 1e-3)
    {
        // Every reference step must be matched: comparing only the common prefix let a mode that recorded fewer
        // losses pass on a partly verified curve and win the gated best.
        int n = reference.Count;
        if (n == 0 || ours.Count == 0) return "no loss was recorded";
        if (ours.Count < n) return $"{ours.Count} losses were recorded; the reference has {n}";
        for (int i = 0; i < n; i++)
        {
            double tolerance = i == 0 ? firstTolerance : laterTolerance;
            // A NaN difference compares false against any tolerance, so a diverged run must be refused explicitly.
            if (double.IsNaN(ours[i]) || double.IsInfinity(ours[i])
                || Math.Abs(ours[i] - reference[i]) > tolerance * Math.Max(1.0, Math.Abs(reference[i])))
                return $"loss at step {i} is {ours[i]:G9}, the reference gives {reference[i]:G9}";
        }

        return null;
    }

    /// <summary>Why the case could not run: no python, no torch, no CUDA. Null when it ran.</summary>
    internal sealed record Deferral(string Reason);

    /// <summary>
    /// How long the PyTorch runs of one case may take together, over every repetition. Measuring every mode compiles
    /// the network several times (torch.compile default, max-autotune and, on CUDA, reduce-overhead, each with and
    /// without channels_last), which dominates a run; 60 minutes by default. PARITY_RUNNER_BUDGET_MINUTES sets it, and
    /// a lane whose hang blame is shorter than the default must set it below that: a runner the harness stops fails
    /// the case with the runner's own progress lines, while a runner the blame stops aborts the test host and every
    /// test after it with only a stack of this thread waiting (PR #1937: the GRU CPU case under a 15-minute blame).
    /// </summary>
    internal static TimeSpan RunnerBudget
    {
        get
        {
            string? configured = Environment.GetEnvironmentVariable("PARITY_RUNNER_BUDGET_MINUTES");
            if (string.IsNullOrWhiteSpace(configured)) return TimeSpan.FromMinutes(60);
            if (!double.TryParse(configured, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double minutes)
                || !(minutes > 0) || double.IsInfinity(minutes))
                throw new InvalidOperationException($"PARITY_RUNNER_BUDGET_MINUTES must be a positive number of minutes, got '{configured}'.");
            return TimeSpan.FromMinutes(minutes);
        }
    }

    internal static string PythonExecutable
        => Environment.GetEnvironmentVariable("PARITY_PYTHON") is { Length: > 0 } configured ? configured : "python";

    private static readonly Lazy<string?> TorchProbe = new(ProbeTorch);

    /// <summary>
    /// Why <see cref="PythonExecutable"/> cannot run the PyTorch references here, or null when it imports torch. Probed
    /// once per process with <c>python -c "import torch"</c>. Only a missing capability is a reason: no interpreter on
    /// PATH, the Windows Store app-execution alias standing in for one (it exits 9009 with "Python was not found"),
    /// or an interpreter without torch. Any other failure of the probe returns null, so the test runs and reports the
    /// real error instead of skipping it.
    /// </summary>
    internal static string? TorchUnavailableReason => TorchProbe.Value;

    private static string? ProbeTorch()
    {
        var psi = new ProcessStartInfo(PythonExecutable)
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        psi.ArgumentList.Add("-c");
        psi.ArgumentList.Add("import torch");
        Process? process;
        try { process = Process.Start(psi); }
        catch (System.ComponentModel.Win32Exception)
        {
            return $"'{PythonExecutable}' is not on PATH; set PARITY_PYTHON to a Python with torch installed.";
        }
        if (process is null) return null;
        using (process)
        {
            var stdoutTask = process.StandardOutput.ReadToEndAsync();
            var stderrTask = process.StandardError.ReadToEndAsync();
            if (!process.WaitForExit(120_000))
            {
                try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
                return null;
            }
            string output = stderrTask.GetAwaiter().GetResult() + stdoutTask.GetAwaiter().GetResult();
            if (process.ExitCode == 0) return null;
            if (process.ExitCode == 9009 || output.Contains("Python was not found", StringComparison.Ordinal))
                return $"'{PythonExecutable}' is the Windows Store app-execution alias, not an interpreter; set PARITY_PYTHON to a Python with torch installed.";
            if (output.Contains("No module named 'torch'", StringComparison.Ordinal))
                return $"torch is not installed for '{PythonExecutable}'; set PARITY_PYTHON to a Python with torch installed.";
            return null;
        }
    }

    /// <summary>A coarse identity for comparing ratios: only numbers from the same machine class compare.</summary>
    /// <summary>
    /// Ratios are only comparable on like hardware, so baselines are keyed by machine class, including the CPU
    /// model: the hosted pool behind one runner label mixes models, and on a faster one PyTorch's MLP step fell
    /// from 4.25 ms to 1.39 ms while ours fell from 9.74 to 7.62, moving the ratio from 2.3x to 5.5x with no code
    /// change. A GPU case adds the device model too. An unseen machine class defers; it never compares against
    /// another's baseline.
    /// </summary>
    internal static string MachineKey(string device, string? gpuName = null, bool? cudnnAutocastConv = null)
    {
        string key = $"{OsName()}-{RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant()}-" +
                     $"{Environment.ProcessorCount}cpu-{Slug(CpuModel())}-{device}";
        if (!string.IsNullOrWhiteSpace(gpuName)) key += "-" + Slug(gpuName);
        if (cudnnAutocastConv is bool cudnn) key += cudnn ? "-cudnn" : "-nocudnn";
        return key;
    }

    private static bool SpecHasAutocastConv(JsonElement spec)
    {
        if (AutocastOf(spec) is null || !spec.TryGetProperty("layers", out var layers) || layers.ValueKind != JsonValueKind.Array)
            return false;
        foreach (var layer in layers.EnumerateArray())
        {
            if (layer.TryGetProperty("type", out var typeProp) && typeProp.GetString() is "conv2d" or "basicblock")
                return true;
        }
        return false;
    }

    private static string Slug(string text)
    {
        var slug = new string(text.ToLowerInvariant().Select(c => char.IsLetterOrDigit(c) ? c : '-').ToArray());
        while (slug.Contains("--")) slug = slug.Replace("--", "-");
        slug = slug.Trim('-');
        return slug.Length == 0 ? "unknown" : slug;
    }

    /// <summary>The CPU model string the OS reports, or "unknown".</summary>
    internal static string CpuModel()
    {
        try
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux) && File.Exists("/proc/cpuinfo"))
            {
                var line = File.ReadLines("/proc/cpuinfo").FirstOrDefault(l => l.StartsWith("model name", StringComparison.Ordinal));
                if (line is not null && line.IndexOf(':') is var colon and >= 0) return line.Substring(colon + 1).Trim();
            }
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            {
                using var key = Microsoft.Win32.Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
                if (key?.GetValue("ProcessorNameString") is string name) return name.Trim();
            }
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
            {
                var psi = new ProcessStartInfo("sysctl", "-n machdep.cpu.brand_string") { RedirectStandardOutput = true, UseShellExecute = false };
                using var process = Process.Start(psi);
                if (process is not null)
                {
                    string output = process.StandardOutput.ReadToEnd().Trim();
                    process.WaitForExit();
                    if (output.Length > 0) return output;
                }
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException or System.ComponentModel.Win32Exception)
        {
        }

        return "unknown";
    }

    private static string OsName()
        => RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "windows"
         : RuntimeInformation.IsOSPlatform(OSPlatform.Linux) ? "linux"
         : RuntimeInformation.IsOSPlatform(OSPlatform.OSX) ? "macos"
         : "other";

    internal static (CaseResult? Result, Deferral? Deferred) Run(string root, string network, string device)
    {
        if (device != "cpu" && device != "cuda") throw new ArgumentException($"Unknown device '{device}'.", nameof(device));
        if (TorchUnavailableReason is { } noTorch) return (null, new Deferral(noTorch));
        DirectGpuTensorEngine? gpu = null;
        if (device == "cuda")
        {
            try { gpu = new DirectGpuTensorEngine(); }
            catch (Exception ex) { return (null, new Deferral($"no GPU backend ({ex.GetType().Name}: {ex.Message}).")); }
            if (!gpu.IsGpuAvailable)
            {
                gpu.Dispose();
                return (null, new Deferral("no GPU available to AiDotNet.Tensors."));
            }
        }

        try
        {
            return RunWith(root, network, device, gpu);
        }
        finally
        {
            gpu?.Dispose();
        }
    }

    /// <summary>
    /// Runs the two sides <c>repeats</c> times (from the spec, default 1), alternating, and combines them. On a shared
    /// runner a burst of neighbour load lands on one side of one repetition; alternating spreads it, and the gated
    /// statistic (the median over repetitions of each repetition's paired min/min ratio, see
    /// <see cref="CaseResult.StepRatio"/>) drops the repetition it hit. Measured on the hosted 4-core runner:
    /// single-shot min/min ratios of 2.05, 2.12 and 2.82 for the unchanged MLP.
    /// </summary>
    private static (CaseResult? Result, Deferral? Deferred) RunWith(string root, string network, string device, DirectGpuTensorEngine? gpu)
    {
        string specPath = Path.Combine(root, "parity", "networks", network + ".json");
        var specJson = ReadJson(specPath);
        int repeats = 1;
        if (specJson.TryGetProperty("repeats", out var repeatsElement))
        {
            if (repeatsElement.ValueKind != JsonValueKind.Number || !repeatsElement.TryGetInt32(out repeats) || repeats < 1)
                throw new InvalidDataException($"{specPath}: \"repeats\" must be a positive integer, got {repeatsElement.GetRawText()}.");
        }
        var torchRuns = new List<SideResult>();
        var tensorsRuns = new List<SideResult>();
        var roundRatios = new List<double>();
        string machineKey = MachineKey(device);
        var budget = RunnerBudget;
        var caseClock = Stopwatch.StartNew();
        for (int r = 0; r < repeats; r++)
        {
            var remaining = budget - caseClock.Elapsed;
            if (remaining <= TimeSpan.Zero)
                throw new TimeoutException($"{network} on {device}: {r} of {repeats} repetitions took {caseClock.Elapsed:hh\\:mm\\:ss}, " +
                                           $"past the PyTorch runner budget of {budget} (PARITY_RUNNER_BUDGET_MINUTES).");
            var (once, deferred) = RunOnce(root, network, device, gpu, remaining);
            if (deferred is not null) return (null, deferred);
            if (once is null) throw new InvalidOperationException("A repetition returned neither a result nor a deferral.");
            torchRuns.Add(once.Torch);
            tensorsRuns.Add(once.Tensors);
            roundRatios.Add(once.StepRatio);
            machineKey = once.MachineKey;
        }

        var result = new CaseResult(network, device, machineKey, Combine(torchRuns), Combine(tensorsRuns), roundRatios);
        WriteArtifact(result);
        return (result, null);
    }

    /// <summary>
    /// Fastest step over every repetition (gated); median of medians and of IQRs; losses and the mode table from
    /// the first; the best mode is the one of the repetition that ran fastest.
    /// </summary>
    private static SideResult Combine(List<SideResult> runs)
    {
        if (runs.Count == 1) return runs[0];
        static double Median(IEnumerable<double> values) => MedianOf(values);

        static PhaseStats CombineStats(IReadOnlyList<PhaseStats> stats) => new(
            Median(stats.Select(s => s.MedianMs)),
            Median(stats.Select(s => s.IqrMs)),
            stats.Min(s => s.MinMs),
            stats.Sum(s => s.Samples));

        var phases = runs[0].Phases.Keys.ToDictionary(
            phase => phase,
            phase => CombineStats(runs.Select(r => r.Phases[phase]).ToList()));
        // Repetitions can pick different best modes. The reported best combines only those that picked the fastest
        // repetition's mode, so its median and spread describe the mode it is labelled with; the gated minimum is
        // unchanged, since the fastest repetition is one of them.
        var fastest = runs.OrderBy(r => r.Best.MinMs).First();
        var sameMode = runs.Where(r => r.BestMode == fastest.BestMode).Select(r => r.Best).ToList();
        return new SideResult(runs[0].Framework, runs[0].Version, phases, runs[0].Losses,
            fastest.BestMode, CombineStats(sameMode), runs[0].Modes);
    }

    private static (CaseResult? Result, Deferral? Deferred) RunOnce(string root, string network, string device, DirectGpuTensorEngine? gpu, TimeSpan timeout)
    {
        string spec = Path.Combine(root, "parity", "networks", network + ".json");
        string work = Path.Combine(Path.GetTempPath(), "aidotnet-parity", network + "-" + device + "-" + Guid.NewGuid().ToString("N").Substring(0, 8));
        Directory.CreateDirectory(work);

        var psi = new ProcessStartInfo(PythonExecutable)
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (var arg in new[] { Path.Combine(root, "tools", "parity", "run_torch_network.py"), "--spec", spec, "--workdir", work, "--device", device })
            psi.ArgumentList.Add(arg);

        Process process;
        try
        {
            process = Process.Start(psi) ?? throw new InvalidOperationException("Process.Start returned null.");
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return (null, new Deferral($"'{PythonExecutable}' is not on PATH; set PARITY_PYTHON to a Python with torch installed."));
        }

        // Drain both pipes at once. Reading stdout to the end first deadlocks as soon as the runner fills the stderr
        // pipe (torch writes warnings there): the child blocks on its next write and never exits.
        var stdoutTask = process.StandardOutput.ReadToEndAsync();
        var stderrTask = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit((int)Math.Min(int.MaxValue, Math.Ceiling(timeout.TotalMilliseconds))))
        {
            try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            process.WaitForExit();
            // The pipes close with the process tree, so what the runner printed so far (a line per finished mode) is
            // read in full and says where the time went.
            string progress = stderrTask.GetAwaiter().GetResult().Trim();
            throw new TimeoutException($"PyTorch runner for {network} on {device} did not finish within {timeout:hh\\:mm\\:ss} " +
                                       $"(PARITY_RUNNER_BUDGET_MINUTES, {RunnerBudget} per case); it was stopped. Its output so far:" +
                                       $"{Environment.NewLine}{Tail(progress, 4000)}");
        }

        string stdout = stdoutTask.GetAwaiter().GetResult();
        string stderr = stderrTask.GetAwaiter().GetResult();
        if (process.ExitCode == 3) return (null, new Deferral(DeferralReason(stderr)));
        if (process.ExitCode != 0)
            throw new InvalidOperationException($"PyTorch runner failed ({process.ExitCode}):{Environment.NewLine}{stderr}{stdout}");

        var torchJson = ReadJson(Path.Combine(work, "torch.json"));
        var torch = LoadTorchResult(torchJson);
        string? gpuName = torchJson.GetProperty("machine").TryGetProperty("gpu", out var gpuElement)
                          && gpuElement.ValueKind == JsonValueKind.String
            ? gpuElement.GetString()
            : null;
        var specJson = ReadJson(spec);
        bool? cudnnAutocastConv = device == "cuda" && SpecHasAutocastConv(specJson)
            ? gpu is not null && gpu.SupportsEffectiveAutocastConv(AiDotNet.Tensors.Engines.Gpu.PrecisionMode.Float16)
            : null;
        var tensors = RunTensors(specJson, work, gpu, torch.Losses);
        return (new CaseResult(network, device, MachineKey(device, gpuName, cudnnAutocastConv), torch, tensors), null);
    }

    /// <summary>
    /// The runner's own DEFERRED line(s) when it printed any, else all of its stderr. torch prints warnings ahead of
    /// them (a TF32 deprecation notice on every run), and the skip summary shows only a reason's first few hundred
    /// characters, so the whole stderr as the reason hid why the case deferred.
    /// </summary>
    internal static string DeferralReason(string stderr)
    {
        var lines = stderr.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)
            .Select(l => l.Trim())
            .Where(l => l.StartsWith("DEFERRED:", StringComparison.Ordinal))
            .Select(l => l.Substring("DEFERRED:".Length).Trim())
            .ToList();
        return lines.Count > 0 ? string.Join(" ", lines) : stderr.Trim();
    }

    private static string Tail(string text, int maxChars)
        => text.Length <= maxChars ? text : "..." + text.Substring(text.Length - maxChars);

    /// <summary>Latest result per case, for tooling and for the stamped evidence the GPU lane commits.</summary>
    internal static string ArtifactPath(string network, string device)
        => Path.Combine(Path.GetTempPath(), "aidotnet-parity", $"{network}-{device}-latest.json");

    private static void WriteArtifact(CaseResult r)
    {
        var doc = new
        {
            network = r.Network,
            device = r.Device,
            machineKey = r.MachineKey,
            stepRatio = r.StepRatio,
            roundStepRatios = r.RoundStepRatios,
            unpairedMinRatio = r.UnpairedMinRatio,
            medianStepRatio = r.MedianStepRatio,
            noiseBand = r.NoiseBand,
            protocol = Protocol,
            torch = new { version = r.Torch.Version, bestMode = r.Torch.BestMode, best = r.Torch.Best, modes = r.Torch.Modes, phases = r.Torch.Phases, losses = r.Torch.Losses },
            tensors = new { version = r.Tensors.Version, bestMode = r.Tensors.BestMode, best = r.Tensors.Best, modes = r.Tensors.Modes, phases = r.Tensors.Phases, losses = r.Tensors.Losses },
        };
        File.WriteAllText(ArtifactPath(r.Network, r.Device), JsonSerializer.Serialize(doc, new JsonSerializerOptions { WriteIndented = true }));
    }

    private static JsonElement ReadJson(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.Clone();
    }

    private static PhaseStats ReadStats(JsonElement e) => new(
        e.GetProperty("medianMs").GetDouble(),
        e.GetProperty("iqrMs").GetDouble(),
        e.GetProperty("minMs").GetDouble(),
        e.GetProperty("samples").GetInt32());

    private static SideResult LoadTorchResult(JsonElement root)
    {
        int protocol = root.TryGetProperty("protocol", out var p) && p.ValueKind == JsonValueKind.Number ? p.GetInt32() : 1;
        if (protocol != Protocol)
            throw new InvalidDataException(
                $"torch.json was written under parity protocol {protocol}; this harness reads protocol {Protocol}.");
        var phases = root.GetProperty("phases").EnumerateObject().ToDictionary(e => e.Name, e => ReadStats(e.Value));
        var losses = root.GetProperty("losses").EnumerateArray().Select(l => l.GetDouble()).ToList();
        var modes = root.GetProperty("modes").EnumerateArray().Select(m => new ModeResult(
            m.GetProperty("name").GetString() ?? "unknown",
            m.GetProperty("status").GetString() ?? "unknown",
            m.TryGetProperty("reason", out var reason) ? reason.GetString() : null,
            m.TryGetProperty("step", out var step) ? ReadStats(step) : null)).ToList();
        var best = root.GetProperty("best");
        return new SideResult("torch", root.GetProperty("frameworkVersion").GetString() ?? "unknown", phases, losses,
            best.GetProperty("mode").GetString() ?? "unknown", ReadStats(best.GetProperty("step")), modes);
    }

    private static float[] ReadFloats(BinaryReader reader, int count)
    {
        var bytes = reader.ReadBytes(count * sizeof(float));
        if (bytes.Length != count * sizeof(float))
            throw new InvalidDataException($"Expected {count} floats, found {bytes.Length / sizeof(float)}.");
        var values = new float[count];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }

    /// <summary>How the Tensors side runs a training step.</summary>
    internal enum TensorsMode
    {
        /// <summary>The eager tape, synchronising the stream at every phase boundary: the reported phase breakdown.</summary>
        PhaseSynchronized,

        /// <summary>The eager tape, one synchronisation per step.</summary>
        Eager,

        /// <summary>The compiled training plan (forward, backward and a fused SGD update, replayed per Step()).</summary>
        Compiled,
    }

    private sealed record TrainRun(IReadOnlyDictionary<string, PhaseStats> Phases, IReadOnlyList<double> Losses, string? Note = null);

    /// <summary>The spec's loss-agreement bounds (first step, later steps); the FP32 defaults when it sets none.</summary>
    internal static (double First, double Later) LossTolerance(JsonElement spec)
    {
        if (!spec.TryGetProperty("lossTolerance", out var t)) return (1e-4, 1e-3);
        if (t.ValueKind != JsonValueKind.Array || t.GetArrayLength() != 2)
            throw new InvalidDataException($"\"lossTolerance\" must be [first, later], got {t.GetRawText()}.");
        return (t[0].GetDouble(), t[1].GetDouble());
    }

    /// <summary>
    /// The spec's autocast precision (#1549): "fp16" trains every Tensors mode under the FP16 autocast scope, against
    /// PyTorch under torch.autocast(float16). Null for plain FP32.
    /// </summary>
    internal static string? AutocastOf(JsonElement spec)
    {
        if (!spec.TryGetProperty("autocast", out var a) || a.ValueKind == JsonValueKind.Null) return null;
        string? value = a.GetString();
        if (value != "fp16") throw new InvalidDataException($"unsupported \"autocast\": {a.GetRawText()}.");
        return value;
    }

    /// <summary>
    /// Trains the spec's network with Tensors in every mode, each from the weights PyTorch wrote. With
    /// <paramref name="gpu"/> the whole step runs on the device: data and parameters are uploaded once and the
    /// update is the device-side SGD kernel. The phase-synchronised eager run is the reported breakdown; the
    /// fastest mode whose losses agree with <paramref name="reference"/> is the gated best. A mode that throws is
    /// a Tensors defect and fails the case.
    /// </summary>
    private static SideResult RunTensors(JsonElement spec, string work, DirectGpuTensorEngine? gpu, IReadOnlyList<double> reference)
    {
        // Parse the spec before touching process-global state: a malformed spec throws here, and nothing is left
        // swapped (the engine, or a disposed GPU engine, would otherwise leak into every later test).
        var (firstTolerance, laterTolerance) = LossTolerance(spec);
        string? autocast = AutocastOf(spec);
        var previous = AiDotNetEngine.Current;
        string? previousAutocast = Environment.GetEnvironmentVariable("AIDOTNET_AUTOCAST");
        try
        {
            // The CPU case must run on the CPU engine: on a machine with a GPU the default engine is the GPU engine, so
            // the "cpu" case trained and timed the GPU engine over host tensors.
            AiDotNetEngine.Current = gpu is not null ? gpu : new CpuEngine();
            // The compiled plan opens its autocast scope from AIDOTNET_AUTOCAST at every step (CompiledTrainingPlan.StepCore);
            // the eager loop opens one itself (TrainTensors). Set from the spec unconditionally, so an FP32 spec clears an
            // ambient value instead of silently training under it, and restored after.
            Environment.SetEnvironmentVariable("AIDOTNET_AUTOCAST", autocast);
            var phased = TrainTensors(spec, work, gpu, TensorsMode.PhaseSynchronized);
            var runs = new List<(string Name, TrainRun Run)> { ("eager", phased) };
            // On the CPU nothing synchronises, so the phase-synchronised run already is the plain eager step.
            if (gpu is not null) runs[0] = ("eager (phase-synchronised)", phased);
            if (gpu is not null) runs.Add(("eager", TrainTensors(spec, work, gpu, TensorsMode.Eager)));
            runs.Add(("compiled", TrainTensors(spec, work, gpu, TensorsMode.Compiled)));
            // The thread budgets the PyTorch runner tries: its default (the physical cores, as ours) and every logical
            // core. SMT siblings help some networks on either side, so each side gets both.
            int defaultThreads = CpuParallelSettings.MaxDegreeOfParallelism;
            if (gpu is null && Environment.ProcessorCount > defaultThreads)
            {
                int logical = Environment.ProcessorCount;
                CpuParallelSettings.MaxDegreeOfParallelism = logical;
                try
                {
                    runs.Add(($"eager@{logical}threads", TrainTensors(spec, work, gpu, TensorsMode.Eager)));
                    runs.Add(($"compiled@{logical}threads", TrainTensors(spec, work, gpu, TensorsMode.Compiled)));
                }
                finally
                {
                    CpuParallelSettings.MaxDegreeOfParallelism = defaultThreads;
                }
            }

            var modes = runs.Select(r =>
            {
                string? mismatch = LossMismatch(r.Run.Losses, reference, firstTolerance, laterTolerance);
                return new ModeResult(r.Name, mismatch is null ? "ok" : "rejected", mismatch ?? r.Run.Note, r.Run.Phases["step"]);
            }).ToList();
            // The fastest agreeing mode, first on a tie. Pattern-matched so the compiler sees that the chosen step is
            // non-null: the earlier `?? double.MaxValue` and `?? phased step` fallbacks were unreachable, and the
            // second would have silently substituted the phased step had that contract ever broken.
            (string Name, PhaseStats Step)? best = null;
            foreach (var m in modes)
                if (m.Status == "ok" && m.Step is { } step && (best is null || step.MinMs < best.Value.Step.MinMs))
                    best = (m.Name, step);
            if (best is not { } chosen)
                throw new InvalidOperationException(
                    "No Tensors mode reproduced PyTorch's loss curve: " +
                    string.Join("; ", modes.Select(m => $"{m.Name}: {m.Reason}")));
            return new SideResult(
                "AiDotNet.Tensors",
                typeof(Tensor<>).Assembly.GetName().Version?.ToString() ?? "unknown",
                phased.Phases,
                phased.Losses,
                chosen.Name,
                chosen.Step,
                modes);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            Environment.SetEnvironmentVariable("AIDOTNET_AUTOCAST", previousAutocast);
        }
    }

    // More than any spec's parameter count (ResNet-18: 11.2M) and batch; readers consume what they need.
    private const int RandomParameterFloats = 12_000_000, RandomDataFloats = 2_000_000;
    private const float RandomParameterScale = 0.05f;

    /// <summary>
    /// Writes <c>weights.bin</c> and <c>data.bin</c> into <paramref name="work"/> from the spec's seed: uniform values in
    /// [-0.05, 0.05] for the parameters and [-1, 1] for the data. For measurements that need no PyTorch run.
    /// </summary>
    private static void WriteRandomWeightsAndData(JsonElement spec, string work)
    {
        Directory.CreateDirectory(work);
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(spec.GetProperty("seed").GetInt32());
        void WriteRandom(string file, int count, float scale)
        {
            using var writer = new BinaryWriter(File.Create(Path.Combine(work, file)));
            for (int i = 0; i < count; i++) writer.Write((float)((rng.NextDouble() * 2 - 1) * scale));
        }
        WriteRandom("weights.bin", RandomParameterFloats, RandomParameterScale);
        WriteRandom("data.bin", RandomDataFloats, 1f);
    }

    /// <summary>
    /// The host/device crossings of one warmed-up training step of <paramref name="network"/> on the GPU engine,
    /// grouped by engine operation, with random weights and data (no PyTorch run needed). For finding the residency
    /// gaps of each network the head-to-head trains.
    /// </summary>
    internal static Dictionary<string, int> MeasureStepCrossings(string root, string network, DirectGpuTensorEngine gpu, int warmupSteps)
    {
        var spec = ReadJson(Path.Combine(root, "parity", "networks", network + ".json"));
        string work = Path.Combine(Path.GetTempPath(), "aidotnet-residency", network);
        WriteRandomWeightsAndData(spec, work);
        var previous = AiDotNetEngine.Current;
        // The spec decides autocast, as in MeasureCompiledStepCounts: an FP16 spec's casts are crossings to count, and an
        // inherited AIDOTNET_AUTOCAST=fp16 must not count an FP32 spec under autocast.
        string? previousAutocast = Environment.GetEnvironmentVariable("AIDOTNET_AUTOCAST");
        AiDotNetEngine.Current = gpu;
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_AUTOCAST", AutocastOf(spec));
            var capture = new StepCrossingCapture(warmupSteps);
            TrainTensors(spec, work, gpu, TensorsMode.PhaseSynchronized, capture);
            return capture.Crossings ?? throw new InvalidOperationException("the measured step never ran.");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            Environment.SetEnvironmentVariable("AIDOTNET_AUTOCAST", previousAutocast);
        }
    }

    /// <summary>
    /// What one steady-state compiled training step of <c>network</c> costs in countable units (#1096 P0.7): managed
    /// bytes allocated per step and, on CUDA, the captured step graph's kernel, memcpy and memset nodes. Random weights
    /// and data, so no PyTorch run is needed; on the CPU the step runs on one thread, so the allocation count is exact and
    /// independent of other tests and of the runner's core count.
    /// </summary>
    internal static StepCounts MeasureCompiledStepCounts(string root, string network, DirectGpuTensorEngine? gpu,
        int warmupSteps = 5, int measuredSteps = 10)
    {
        var spec = ReadJson(Path.Combine(root, "parity", "networks", network + ".json"));
        string work = Path.Combine(Path.GetTempPath(), "aidotnet-stepcounts", network + "-" + (gpu is null ? "cpu" : "cuda"));
        WriteRandomWeightsAndData(spec, work);

        var previous = AiDotNetEngine.Current;
        int previousThreads = CpuParallelSettings.MaxDegreeOfParallelism;
        // The spec decides autocast, not the caller's environment: an inherited AIDOTNET_AUTOCAST=fp16 would otherwise
        // count an autocast step against an FP32 baseline.
        string? autocast = AutocastOf(spec);
        string? previousAutocast = Environment.GetEnvironmentVariable("AIDOTNET_AUTOCAST");
        try
        {
            AiDotNetEngine.Current = gpu is not null ? gpu : new CpuEngine();
            if (gpu is null) CpuParallelSettings.MaxDegreeOfParallelism = 1;
            Environment.SetEnvironmentVariable("AIDOTNET_AUTOCAST", autocast);
            var counts = new StepCounts(warmupSteps, measuredSteps);
            TrainTensors(spec, work, gpu, TensorsMode.Compiled, counts: counts);
            return counts;
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            CpuParallelSettings.MaxDegreeOfParallelism = previousThreads;
            Environment.SetEnvironmentVariable("AIDOTNET_AUTOCAST", previousAutocast);
        }
    }

    /// <summary>The counts <see cref="MeasureCompiledStepCounts"/> fills in.</summary>
    internal sealed class StepCounts
    {
        internal StepCounts(int warmupSteps, int measuredSteps)
        {
            WarmupSteps = warmupSteps;
            MeasuredSteps = measuredSteps;
        }

        internal int WarmupSteps { get; }
        internal int MeasuredSteps { get; }
        /// <summary>Managed bytes allocated on the stepping thread per steady-state Step(), averaged over the measured steps.</summary>
        internal long AllocatedBytesPerStep { get; set; }
        /// <summary>Kernel nodes of the captured step graph (CUDA; null without one).</summary>
        internal int? KernelNodes { get; set; }
        internal int? MemcpyNodes { get; set; }
        internal int? MemsetNodes { get; set; }
        /// <summary>Each memset node's bytes and the kernel it feeds (CUDA; see GraphNodeCounts.MemsetSources).</summary>
        internal string? MemsetSources { get; set; }
        /// <summary>Why no graph was captured, when none was (CUDA).</summary>
        internal string? GraphCaptureFailure { get; set; }
    }

    private sealed class StepCrossingCapture
    {
        internal StepCrossingCapture(int measuredStep) => MeasuredStep = measuredStep;
        internal int MeasuredStep { get; }
        internal Dictionary<string, int>? Crossings { get; set; }
    }

    /// <summary>
    /// Trains through <see cref="AiDotNet.Tensors.Engines.Compilation.TensorCodec.CompileTraining{T}"/>: one Step() is
    /// the whole training step, so only the "step" phase is measured (the per-phase entries repeat it for the report).
    /// </summary>
    /// <summary>
    /// The warmup lasts "warmupSteps" steps AND at least "warmupMs" milliseconds (default 1000), on both sides. A
    /// step count alone timed the device side while an idle GPU was still raising its clocks: at 5 steps (~50 ms) a
    /// ResNet-18 arm that happened to warm the card first (e.g. with online kernel tuning) measured ~1.2 ms a step
    /// faster than the same kernels without it.
    /// </summary>
    internal static double WarmupMilliseconds(JsonElement spec)
        => spec.TryGetProperty("warmupMs", out var w) && w.ValueKind == JsonValueKind.Number ? w.GetDouble() : DefaultWarmupMs;

    internal const double DefaultWarmupMs = 1000;

    private static TrainRun TrainCompiled(JsonElement spec, IEngine engine, List<Func<Tensor<float>, Tensor<float>>> layers,
        List<Tensor<float>> parameters, Tensor<float> x, Tensor<float> y, double lr, DirectGpuTensorEngine? gpu,
        StepCounts? counts = null)
    {
        var allAxes = new[] { 0, 1 };
        using var plan = AiDotNet.Tensors.Engines.Compilation.TensorCodec.CompileTraining<float>(() =>
        {
            var h = x;
            foreach (var layer in layers) h = layer(h);
            engine.ReduceMean(engine.TensorSquare(engine.TensorSubtract(h, y)), allAxes, keepDims: false);
        }, parameters.ToArray());
        plan.ConfigureOptimizer(AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD, lr);
        void Sync() => gpu?.SynchronizeStream();

        if (counts is not null)
        {
            // Steady state only: the warmup compiles, captures and sizes every buffer.
            for (int i = 0; i < counts.WarmupSteps; i++) { plan.Step(); Sync(); }
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < counts.MeasuredSteps; i++) { plan.Step(); Sync(); }
            counts.AllocatedBytesPerStep = (GC.GetAllocatedBytesForCurrentThread() - before) / counts.MeasuredSteps;
            if (gpu is not null)
            {
                counts.GraphCaptureFailure = plan.GraphCaptureFailureReason;
                // This plan's own graph, counted when it was captured: no failure reason does not mean a capture ran
                // (AIDOTNET_CUDA_GRAPH_STEP=0 skips it), and a backend's last counts can be another capture's.
                if (plan.StepGraphNodeCounts is { } nodes)
                {
                    counts.KernelNodes = nodes.Kernel;
                    counts.MemcpyNodes = nodes.Memcpy;
                    counts.MemsetNodes = nodes.Memset;
                    counts.MemsetSources = nodes.MemsetSources;
                }
            }
            return new TrainRun(new Dictionary<string, PhaseStats>(), Array.Empty<double>());
        }

        int warmup = spec.GetProperty("warmupSteps").GetInt32();
        int measured = spec.GetProperty("measuredSteps").GetInt32();
        int lossSteps = spec.GetProperty("lossAgreementSteps").GetInt32();
        double warmupMs = WarmupMilliseconds(spec);
        var steps = new List<double>();
        var losses = new List<double>();
        var sw = new Stopwatch();
        var warmClock = Stopwatch.StartNew();
        int measuredSoFar = 0;
        for (int step = 0; measuredSoFar < measured; step++)
        {
            bool measuring = step >= warmup && warmClock.Elapsed.TotalMilliseconds >= warmupMs;
            Sync();
            sw.Restart();
            var loss = plan.Step();
            Sync();
            double t = sw.Elapsed.TotalMilliseconds;
            if (step < lossSteps) losses.Add(loss.GetFlat(0));
            if (measuring) { steps.Add(t); measuredSoFar++; }
        }

        // On the GPU the plan replays the step as one CUDA graph unless capture failed; say which, since an unreplayed
        // step pays every launch.
        string? note = gpu is null ? null : plan.GraphCaptureFailureReason is { } why ? "no CUDA graph: " + why : "CUDA graph replay";
        return new TrainRun(new Dictionary<string, PhaseStats> { ["step"] = Stats(steps) }, losses, note);
    }

    private static TrainRun TrainTensors(JsonElement spec, string work, DirectGpuTensorEngine? gpu, TensorsMode mode,
        StepCrossingCapture? capture = null, StepCounts? counts = null)
    {
        IEngine engine = AiDotNetEngine.Current;
        Tensor<float> Place(Tensor<float> tensor) => gpu is null ? tensor : gpu.UploadToGpu(tensor, GpuTensorRole.General);
        int batch = spec.GetProperty("batch").GetInt32();
        var inputShape = spec.TryGetProperty("inputShape", out var shapeElement)
            ? shapeElement.EnumerateArray().Select(d => d.GetInt32()).ToArray()
            : new[] { spec.GetProperty("inputDim").GetInt32() };

        // Mirrors tools/parity/run_torch_network.py layer for layer: the same shape arithmetic and the
        // same weights.bin order (each parameterised layer's weight, then its bias).
        var parameters = new List<Tensor<float>>();
        // PyTorch's BatchNorm2d and LayerNorm default; the runner builds both with it.
        const double NormEpsilon = 1e-5;
        Tensor<float> BatchNorm(Tensor<float> h, Tensor<float> gamma, Tensor<float> beta)
            => engine.BatchNorm(h, gamma, beta, NormEpsilon, out _, out _);
        Tensor<float> Activate(Tensor<float> h, FusedActivationType activation)
            => activation == FusedActivationType.ReLU ? engine.ReLU(h) : h;
        var layers = new List<Func<Tensor<float>, Tensor<float>>>();
        var shape = inputShape.ToArray();
        using (var reader = new BinaryReader(File.OpenRead(Path.Combine(work, "weights.bin"))))
        {
            Tensor<float> Parameter(int[] parameterShape)
            {
                var data = ReadFloats(reader, parameterShape.Aggregate(1, (a, d) => a * d));
                var tensor = Place(Tensor<float>.FromMemory(data, parameterShape));
                parameters.Add(tensor);
                return tensor;
            }

            // A torch [out, in] linear weight, stored transposed as the [in, out] FusedLinear takes.
            Tensor<float> LinearWeight(int outFeatures, int inFeatures)
            {
                var torchLayout = ReadFloats(reader, outFeatures * inFeatures);
                var data = new float[torchLayout.Length];
                for (int o = 0; o < outFeatures; o++)
                    for (int i = 0; i < inFeatures; i++)
                        data[i * outFeatures + o] = torchLayout[o * inFeatures + i];
                var tensor = Place(new Tensor<float>(data, new[] { inFeatures, outFeatures }));
                parameters.Add(tensor);
                return tensor;
            }

            foreach (var layer in spec.GetProperty("layers").EnumerateArray())
            {
                string kind = layer.TryGetProperty("type", out var typeElement) ? typeElement.GetString() ?? "linear" : "linear";
                var act = layer.TryGetProperty("activation", out var actElement) && actElement.GetString() == "relu"
                    ? FusedActivationType.ReLU
                    : FusedActivationType.None;
                switch (kind)
                {
                    case "linear":
                    {
                        if (shape.Length != 1) throw new InvalidDataException($"linear layer needs a flat input, got [{string.Join(", ", shape)}].");
                        int outDim = layer.GetProperty("out").GetInt32();
                        var w = Parameter(new[] { shape[0], outDim });
                        var b = Parameter(new[] { outDim });
                        layers.Add(h => engine.FusedLinear(h, w, b, act));
                        shape = new[] { outDim };
                        break;
                    }
                    case "conv2d":
                    {
                        int outChannels = layer.GetProperty("out").GetInt32();
                        int k = layer.GetProperty("kernel").GetInt32();
                        int s = layer.TryGetProperty("stride", out var sElement) ? sElement.GetInt32() : 1;
                        int pad = layer.TryGetProperty("padding", out var pElement) ? pElement.GetInt32() : 0;
                        bool hasBias = !layer.TryGetProperty("bias", out var biasElement) || biasElement.GetBoolean();
                        var w = Parameter(new[] { outChannels, shape[0], k, k });
                        var b = hasBias ? Parameter(new[] { outChannels }) : null;
                        layers.Add(h => engine.FusedConv2D(h, w, b, s, s, pad, pad, 1, 1, act));
                        shape = new[] { outChannels, (shape[1] + 2 * pad - k) / s + 1, (shape[2] + 2 * pad - k) / s + 1 };
                        break;
                    }
                    case "batchnorm2d":
                    {
                        var gamma = Parameter(new[] { shape[0] });
                        var beta = Parameter(new[] { shape[0] });
                        layers.Add(h => Activate(BatchNorm(h, gamma, beta), act));
                        break;
                    }
                    case "basicblock":
                    {
                        int inChannels = shape[0], outChannels = layer.GetProperty("out").GetInt32();
                        int s = layer.TryGetProperty("stride", out var sElement) ? sElement.GetInt32() : 1;
                        // The runner's order: conv1, bn1, conv2, bn2, then the projection shortcut when the shape changes.
                        var conv1 = Parameter(new[] { outChannels, inChannels, 3, 3 });
                        var gamma1 = Parameter(new[] { outChannels });
                        var beta1 = Parameter(new[] { outChannels });
                        var conv2 = Parameter(new[] { outChannels, outChannels, 3, 3 });
                        var gamma2 = Parameter(new[] { outChannels });
                        var beta2 = Parameter(new[] { outChannels });
                        bool project = s != 1 || inChannels != outChannels;
                        // Null when the block has no projection; the three are created together.
                        var projection = project
                            ? (Weight: Parameter(new[] { outChannels, inChannels, 1, 1 }),
                               Gamma: Parameter(new[] { outChannels }),
                               Beta: Parameter(new[] { outChannels }))
                            : ((Tensor<float> Weight, Tensor<float> Gamma, Tensor<float> Beta)?)null;
                        layers.Add(h =>
                        {
                            var o = engine.ReLU(BatchNorm(engine.FusedConv2D(h, conv1, null, s, s, 1, 1, 1, 1, FusedActivationType.None), gamma1, beta1));
                            o = BatchNorm(engine.FusedConv2D(o, conv2, null, 1, 1, 1, 1, 1, 1, FusedActivationType.None), gamma2, beta2);
                            var identity = projection is { } p
                                ? BatchNorm(engine.FusedConv2D(h, p.Weight, null, s, s, 0, 0, 1, 1, FusedActivationType.None), p.Gamma, p.Beta)
                                : h;
                            return engine.ReLU(engine.TensorAdd(o, identity));
                        });
                        shape = new[] { outChannels, (shape[1] + 2 - 3) / s + 1, (shape[2] + 2 - 3) / s + 1 };
                        break;
                    }
                    case "globalavgpool":
                    {
                        int channels = shape[0];
                        layers.Add(h => engine.Reshape(engine.GlobalAvgPool2D(h), new[] { batch, channels }));
                        shape = new[] { channels };
                        break;
                    }
                    case "lstm":
                    {
                        int features = shape[1], hidden = layer.GetProperty("hidden").GetInt32();
                        // PyTorch's layout and gate order (i, f, g, o): weight_ih, weight_hh, bias_ih, bias_hh.
                        var weightIh = Parameter(new[] { 4 * hidden, features });
                        var weightHh = Parameter(new[] { 4 * hidden, hidden });
                        var biasIh = Parameter(new[] { 4 * hidden });
                        var biasHh = Parameter(new[] { 4 * hidden });
                        // PyTorch's side runs the fused nn.LSTM, so ours runs the engine's fused sequence op: same
                        // weights and gate order, one tape node with the exact BPTT backward.
                        layers.Add(input => engine.LstmSequenceForward(input, null, null, weightIh, weightHh, biasIh, biasHh));
                        shape = new[] { hidden };
                        break;
                    }
                    case "gru":
                    {
                        int features = shape[1], hidden = layer.GetProperty("hidden").GetInt32();
                        // PyTorch's layout and gate order (r, z, n): weight_ih, weight_hh, bias_ih, bias_hh.
                        var weightIh = Parameter(new[] { 3 * hidden, features });
                        var weightHh = Parameter(new[] { 3 * hidden, hidden });
                        var biasIh = Parameter(new[] { 3 * hidden });
                        var biasHh = Parameter(new[] { 3 * hidden });
                        // nn.GRU on PyTorch's side, the engine's fused sequence op here (reset gate on the candidate's
                        // recurrent sum, as PyTorch); the last step's hidden state goes on.
                        layers.Add(input => engine.GruSequenceForward(input, null, weightIh, weightHh, biasIh, biasHh));
                        shape = new[] { hidden };
                        break;
                    }
                    case "transformer":
                    {
                        int seq = shape[0], model = shape[1];
                        int heads = layer.GetProperty("heads").GetInt32(), ffn = layer.GetProperty("ffn").GetInt32();
                        // nn.TransformerEncoderLayer's order: in_proj, out_proj, linear1, linear2, norm1, norm2.
                        var inProj = LinearWeight(3 * model, model);
                        var inBias = Parameter(new[] { 3 * model });
                        var outProj = LinearWeight(model, model);
                        var outBias = Parameter(new[] { model });
                        var linear1 = LinearWeight(ffn, model);
                        var bias1 = Parameter(new[] { ffn });
                        var linear2 = LinearWeight(model, ffn);
                        var bias2 = Parameter(new[] { model });
                        var norm1Gamma = Parameter(new[] { model });
                        var norm1Beta = Parameter(new[] { model });
                        var norm2Gamma = Parameter(new[] { model });
                        var norm2Beta = Parameter(new[] { model });
                        // torch's encoder layer runs the in-projection as one addmm, attention as fused scaled-dot-product
                        // attention over head-interleaved columns, and each linear with its bias folded in; the fused
                        // engine calls here are the same operations.
                        layers.Add(input =>
                        {
                            var x2 = engine.Reshape(input, new[] { batch * seq, model });
                            var qkv = engine.FusedLinear(x2, inProj, inBias, FusedActivationType.None);
                            Tensor<float> Part(int part)
                                => engine.Reshape(engine.TensorNarrow(qkv, 1, part * model, model), new[] { batch, seq, model });
                            var context = engine.MultiHeadAttentionCore(Part(0), Part(1), Part(2), heads);
                            var attention = engine.FusedLinear(
                                engine.Reshape(context, new[] { batch * seq, model }), outProj, outBias, FusedActivationType.None);
                            var y1 = engine.LayerNorm(engine.TensorAdd(x2, attention), norm1Gamma, norm1Beta, NormEpsilon, out _, out _);
                            var hidden = engine.FusedLinear(y1, linear1, bias1, FusedActivationType.ReLU);
                            var feedForward = engine.FusedLinear(hidden, linear2, bias2, FusedActivationType.None);
                            var y2 = engine.LayerNorm(engine.TensorAdd(y1, feedForward), norm2Gamma, norm2Beta, NormEpsilon, out _, out _);
                            return engine.Reshape(y2, new[] { batch, seq, model });
                        });
                        break;
                    }
                    case "maxpool2d":
                    {
                        int k = layer.GetProperty("size").GetInt32();
                        layers.Add(h => engine.MaxPool2D(h, k));
                        shape = new[] { shape[0], shape[1] / k, shape[2] / k };
                        break;
                    }
                    case "flatten":
                    {
                        int flat = shape.Aggregate(1, (a, d) => a * d);
                        layers.Add(h => engine.Reshape(h, new[] { batch, flat }));
                        shape = new[] { flat };
                        break;
                    }
                    default:
                        throw new InvalidDataException($"unsupported layer type '{kind}'.");
                }
            }
        }

        if (shape.Length != 1) throw new InvalidDataException($"the network must end flat, ends at [{string.Join(", ", shape)}].");
        Tensor<float> x, y;
        using (var reader = new BinaryReader(File.OpenRead(Path.Combine(work, "data.bin"))))
        {
            var xShape = new[] { batch }.Concat(inputShape).ToArray();
            x = Place(Tensor<float>.FromMemory(ReadFloats(reader, xShape.Aggregate(1, (a, d) => a * d)), xShape));
            y = Place(Tensor<float>.FromMemory(ReadFloats(reader, batch * shape[0]), new[] { batch, shape[0] }));
        }

        double lr = spec.GetProperty("optimizer").GetProperty("lr").GetDouble();
        // The same layers traced once into a compiled training plan (forward, backward and a fused SGD update,
        // replayed per Step()): the engine's counterpart to torch.compile or a captured step.
        if (mode == TensorsMode.Compiled)
        {
            if (capture is not null) throw new ArgumentException("The crossing capture inspects the eager tape.", nameof(mode));
            return TrainCompiled(spec, engine, layers, parameters, x, y, lr, gpu, counts);
        }

        // Phase boundaries synchronise only when the phase breakdown is being measured.
        bool phaseSync = mode == TensorsMode.PhaseSynchronized;
        var optimizer = new SgdOptimizer();
        var group = optimizer.AddParamGroup(new Dictionary<string, double> { ["lr"] = lr });
        // The optimizer updates the parameter tensors in place and reads the tape's gradients directly, as
        // torch.optim reads .grad: no gradient is copied into optimizer-owned buffers.
        if (gpu is null)
            foreach (var p in parameters) group.AddParameter(p);
        void Sync() => gpu?.SynchronizeStream();
        var sources = parameters.ToArray();
        var allAxes = new[] { 0, 1 };

        int warmup = capture?.MeasuredStep ?? spec.GetProperty("warmupSteps").GetInt32();
        int measured = capture is null ? spec.GetProperty("measuredSteps").GetInt32() : 1;
        // The crossing capture inspects one exact step, so it keeps the step-count warmup alone.
        double warmupMs = capture is null ? WarmupMilliseconds(spec) : 0;
        int lossSteps = spec.GetProperty("lossAgreementSteps").GetInt32();
        var phases = new Dictionary<string, List<double>>
        {
            ["forward"] = new(), ["backward"] = new(), ["optimizer"] = new(), ["step"] = new(),
        };
        var losses = new List<double>();
        var sw = new Stopwatch();

        // AiDotNet's training call sites (model bases, Optimize()) open a TensorArena around the loop and every
        // top-level tape resets it on dispose, so a step reuses the previous step's buffers. Without it every
        // step's activations and gradients are fresh large-object-heap arrays and the loop measures gen-2 GCs
        // (one every ~1.5 MLP steps) rather than the framework. CPU only: device buffers don't come from it.
        using var stepArena = gpu is null ? AiDotNet.Tensors.Helpers.TensorArena.Create() : null;

        var warmClock = Stopwatch.StartNew();
        int measuredSoFar = 0;
        for (int step = 0; measuredSoFar < measured; step++)
        {
            bool measuring = step >= warmup && warmClock.Elapsed.TotalMilliseconds >= warmupMs;
            Sync();
            // Disposed on failure too, so a throwing step leaves no scope registered on this thread collecting transfers.
            using var crossingScope = capture is not null && step == capture.MeasuredStep
                ? AiDotNet.Tensors.Engines.Diagnostics.GpuResidencyScope.Begin(captureOperations: true)
                : null;
            sw.Restart();
            // An "autocast" spec sets AIDOTNET_AUTOCAST (RunTensors); the compiled plan opens the same scope itself.
            using var stepAutocast = AiDotNet.Tensors.Engines.Gpu.AutocastScope.EnableFromEnvironment();
            using var tape = new GradientTape<float>();
            var h = x;
            foreach (var layer in layers) h = layer(h);
            var loss = engine.ReduceMean(engine.TensorSquare(engine.TensorSubtract(h, y)), allAxes, keepDims: false);
            if (phaseSync) Sync();
            double t1 = sw.Elapsed.TotalMilliseconds;

            var grads = tape.ComputeGradients(loss, sources);
            if (phaseSync) Sync();
            double t2 = sw.Elapsed.TotalMilliseconds;

            var stepGradients = new Tensor<float>[parameters.Count];
            for (int i = 0; i < parameters.Count; i++)
            {
                if (!grads.TryGetValue(parameters[i], out var g))
                    throw new InvalidOperationException($"Tape produced no gradient for parameter {i}.");
                stepGradients[i] = g;
            }
            // One fused update for the whole list, as torch.optim.SGD (foreach) does on the PyTorch side.
            if (gpu is not null && !GpuOptimizer.TrySgdStepMultiTensor(parameters, stepGradients, (float)lr))
            {
                int i = Enumerable.Range(0, parameters.Count).First(k =>
                    parameters[k].TryGetGpuBuffer() is null || stepGradients[k].TryGetGpuBuffer() is null);
                throw new InvalidOperationException(
                    $"Parameter {i} [{string.Join(", ", parameters[i].Shape.ToArray())}]: the device-side SGD step " +
                    $"was refused (parameter on device: {parameters[i].TryGetGpuBuffer() is not null}, gradient on " +
                    $"device: {stepGradients[i].TryGetGpuBuffer() is not null}). That is a residency gap: the step would have to leave the device.");
            }

            // Marks each parameter modified itself, so data derived from the old weights is refreshed.
            if (gpu is null) optimizer.Step(grads);
            Sync();
            double t3 = sw.Elapsed.TotalMilliseconds;
            if (crossingScope is not null && capture is not null)
            {
                crossingScope.Dispose();   // closed here, before the report is read; the using is then a no-op
                capture.Crossings = crossingScope.Events
                    .Where(e => e.Kind != AiDotNet.Tensors.Engines.Diagnostics.GpuTransferKind.Synchronize)
                    .GroupBy(e => $"{e.Kind} {e.Operation ?? "<outside the engine>"}")
                    .ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);
            }

            if (step < lossSteps) losses.Add(loss.GetFlat(0));
            if (measuring)
            {
                measuredSoFar++;
                phases["forward"].Add(t1);
                phases["backward"].Add(t2 - t1);
                phases["optimizer"].Add(t3 - t2);
                phases["step"].Add(t3);
            }
        }

        return new TrainRun(phases.ToDictionary(kv => kv.Key, kv => Stats(kv.Value)), losses);
    }

    private static PhaseStats Stats(List<double> samples)
    {
        var ordered = samples.OrderBy(s => s).ToList();
        double median = ordered.Count % 2 == 1
            ? ordered[ordered.Count / 2]
            : (ordered[ordered.Count / 2 - 1] + ordered[ordered.Count / 2]) / 2.0;
        return new PhaseStats(median, ordered[3 * ordered.Count / 4] - ordered[ordered.Count / 4], ordered[0], ordered.Count);
    }
}
#endif
