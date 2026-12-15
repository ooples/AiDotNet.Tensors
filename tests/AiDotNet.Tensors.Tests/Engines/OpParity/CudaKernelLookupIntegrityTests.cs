// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Every kernel name CudaBackend looks up must actually be defined in a CUDA kernel source (#775).
//
// WHY THIS EXISTS. CudaBackend.BroadcastMultiplyLastAxis asked the kernel cache for
// "broadcast_multiply_last_axis", a name defined NOWHERE. Every call threw kernel-not-found and
// DirectGpuTensorEngine.TensorMultiply swallowed it in a bare catch, returning a correct CPU
// result while doing zero GPU work. It survived because:
//   - the hollow-override probe only counts the THROWING kernel-cache indexer, and this site used
//     TryGetValue, so no KernelMiss was ever recorded; and
//   - broadcast_multiply_FIRST_axis genuinely exists, so the naming looked internally consistent.
// It was found only after the launch-counting fixes cleared the ops that were merely mismeasured.
//
// This guard is static — it reads the sources, needs no GPU, and runs everywhere. It catches the whole
// class at authoring time instead of waiting for an op to be exercised at runtime on CUDA.
#if NETCOREAPP
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.OpParity;

public sealed class CudaKernelLookupIntegrityTests
{
    private static readonly TimeSpan RegexTimeout = TimeSpan.FromSeconds(5);

    // Kernel names CudaBackend looks up that have NO definition in any CUDA kernel source. Each one
    // throws the moment its op runs on CUDA. They are NOT renames — verified against the nearest
    // similarly named kernels:
    // copy_2d_strided, squash, squash_backward and var_axis are now IMPLEMENTED in
    // CudaMissingLookupKernels — each had an unambiguous reference to match (the caller's own index
    // arithmetic, or FusedActivationBackwardMath's exact double-precision math).
    //
    // The four below are deliberately NOT implemented, because implementing them means INVENTING a
    // contract, and a wrong kernel is worse than the current state: today these throw and the caller
    // degrades to a correct CPU result, whereas a wrong kernel would return a plausible wrong answer.
    //   tile_batch    : BOTH CALL SITES ARE THEMSELVES WRONG — this is not just a missing kernel, and
    //                   adding one without fixing them would replace a safe throw-and-fall-back with
    //                   silent corruption. Neither has ever executed (the kernel never existed), so
    //                   nothing has ever validated their arguments. Diagnosis and fix, both verified
    //                   by reading the callers:
    //
    //                   The documented contract is  out[i*repeats + r] = in[i],  total = innerSize*repeats.
    //
    //                   (a) GlobalMeanPoolBackwardGpu wants out[o*reduceSize + r] = grad[o]. It calls
    //                       TileBatch(grad, out, reduceSize, 1) => total reduceSize, into a buffer it
    //                       sized outerSize*reduceSize, and then Scales all totalSize elements — so for
    //                       outerSize > 1 it scales UNINITIALISED memory. The call should be
    //                       TileBatch(grad, out, reduceSize, outerSize), which under the contract above
    //                       yields exactly total = outerSize*reduceSize and out[o*reduceSize+r] = grad[o].
    //
    //                   (b) TileBatchGpu wants the whole input repeated: out[i] = in[i % inputLength],
    //                       an INTERLEAVED tile, not the blocked repeat this contract describes. It also
    //                       never passes batchSize, so this kernel signature cannot express what it
    //                       needs at all. It requires a different kernel (out[idx] = in[idx % inLen]),
    //                       not this one — see the registered tile_last_axis family.
    //
    //                   So: write tile_batch to the documented contract, fix (a)'s arguments, and route
    //                   (b) elsewhere — with a test that exercises outerSize > 1 and batchSize > 1,
    //                   which is precisely the case both callers get wrong today.
    // RATCHETS DOWN ONLY. Define or correctly repoint a kernel and remove its entry. Never add one.
    private static readonly HashSet<string> KnownDangling = new(StringComparer.Ordinal)
    {
    };

    private static string? RepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "src", "AiDotNet.Tensors")))
            dir = dir.Parent;
        return dir?.FullName;
    }

    private static IEnumerable<string> RegisteredKernelNames(string source)
    {
        // Read quoted names only from GetKernelNames' returned array. Matching arbitrary quoted lines in
        // an entire source file admits exception text and diagnostics as fake definitions.
        const string tablePattern =
            @"GetKernelNames\s*\(\s*\)\s*(?:=>|\{[\s\S]*?\breturn)\s*"
            + @"(?:new\s*\[\s*\]\s*)?(?:\[(?<square>[\s\S]*?)\]|\{(?<brace>[\s\S]*?)\})\s*;";
        foreach (Match table in Regex.Matches(source, tablePattern))
        {
            string body = table.Groups["square"].Success
                ? table.Groups["square"].Value
                : table.Groups["brace"].Value;
            foreach (Match name in Regex.Matches(body, @"""([a-z0-9_]+)"""))
                yield return name.Groups[1].Value;
        }
    }

    // The names a kernel class's static GetKernelNames() returns (what CudaBackend hands cuModuleGetFunction), or none
    // when the class has no such method.
    private static IEnumerable<string> InvokedKernelNames(string className)
    {
        var type = typeof(AiDotNet.Tensors.Engines.DirectGpu.DeterministicNormKernels).Assembly.GetTypes()
            .FirstOrDefault(t => t.Name == className && t.Namespace is not null
                && t.Namespace.StartsWith("AiDotNet.Tensors.Engines.DirectGpu.CUDA", StringComparison.Ordinal));
        const System.Reflection.BindingFlags Static = System.Reflection.BindingFlags.Public
            | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static;
        var method = type?.GetMethod("GetKernelNames", Static, null, Type.EmptyTypes, null);
        if (method?.Invoke(null, null) is string[] names) return names;
        // A module emitted once per element type (CudaFFTGenericKernels) registers each type's suffixed names.
        var elementTyped = type?.GetMethod("GetKernelNames", Static, null,
            new[] { typeof(AiDotNet.Tensors.Engines.DirectGpu.FftElementType) }, null);
        if (elementTyped is null) return Array.Empty<string>();
        return Enum.GetValues(typeof(AiDotNet.Tensors.Engines.DirectGpu.FftElementType)).Cast<object>()
            .SelectMany(t => (string[])elementTyped.Invoke(null, new[] { t })!).ToArray();
    }

    // The suffixes a "prefix" + variant lookup can append, from the selector the backend calls; null for an unknown family.
    private static IEnumerable<string>? ReachableSuffixes(string prefix)
    {
        if (prefix.StartsWith("gated_delta_scan_", StringComparison.Ordinal))
            return Enumerable.Range(1, AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaGatedDeltaNetKernels.MaxHeadDim)
                .Select(AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaGatedDeltaNetKernels.Variant)
                .Distinct(StringComparer.Ordinal).ToList();
        if (prefix is "gla_scan_forward" or "gla_scan_backward_warp")
            return Enumerable.Range(1, AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaGlaKernels.MaxHeadDim)
                .Select(AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels.CudaGlaKernels.Variant)
                .Distinct(StringComparer.Ordinal).ToList();
        // A per-element-type module's entry point, selected by FftElementType.KernelSuffix() (_f32, _f16, _bf16).
        if (prefix.StartsWith("fftg_", StringComparison.Ordinal))
            return Enum.GetValues(typeof(AiDotNet.Tensors.Engines.DirectGpu.FftElementType))
                .Cast<AiDotNet.Tensors.Engines.DirectGpu.FftElementType>()
                .Select(AiDotNet.Tensors.Engines.DirectGpu.FftElementTypeExtensions.KernelSuffix).ToList();
        return null;
    }

    [Fact]
    public void EveryCudaKernelLookupHasADefinition()
    {
        string? root = RepoRoot();
        Skip.If(root is null, "Repository sources not present.");
        string cuda = Path.Combine(root!, "src", "AiDotNet.Tensors", "Engines", "DirectGpu", "CUDA");
        Skip.If(!Directory.Exists(cuda), "CUDA backend sources not present.");

        string[] backendFiles = Directory.GetFiles(cuda, "CudaBackend*.cs", SearchOption.TopDirectoryOnly);
        Assert.NotEmpty(backendFiles);
        string backend = string.Join("\n", backendFiles.Select(File.ReadAllText));
        // A lookup followed by "+" names a family ("gated_delta_scan_forward" + variant, the variant picked at run time):
        // it is a prefix, and it needs a defined kernel spelled prefix + "_...".
        var lookups = Regex.Matches(backend,
                @"_kernelCache\s*(?:(?:\.TryGetValue|\.ContainsKey)\s*\(\s*|\[\s*)""([a-z0-9_]+)""(\s*\+)?")
            .Cast<Match>().ToList();
        var lookedUp = new HashSet<string>(
            lookups.Where(m => !m.Groups[2].Success).Select(m => m.Groups[1].Value), StringComparer.Ordinal);
        var lookedUpPrefixes = new HashSet<string>(
            lookups.Where(m => m.Groups[2].Success).Select(m => m.Groups[1].Value), StringComparer.Ordinal);

        var defined = new HashSet<string>(StringComparer.Ordinal);
        // This shared dialect generator is compiled directly, outside CUDA/Kernels.
        Assert.Matches(@"DeterministicNormKernels\.Source\(\s*DeterministicNormKernels\.Dialect\.Cuda\s*\)", backend);
        string normSource = AiDotNet.Tensors.Engines.DirectGpu.DeterministicNormKernels.Source(
            AiDotNet.Tensors.Engines.DirectGpu.DeterministicNormKernels.Dialect.Cuda);
        foreach (Match definition in Regex.Matches(normSource, @"__global__[\s\S]{0,120}?\bvoid\s+(\w+)\s*\("))
            defined.Add(definition.Groups[1].Value);
        // Sources that exist only at run time: the source-generated row-fusion module (CompiledFusedKernels, emitted by
        // AiDotNet.Tensors.Generators) and the FusionTileLinker cross-layer norm+RoPE tile. Each counts only when the
        // backend actually hands it to CompileKernelModule, and only the __global__ definitions in the compiled text.
        var runtimeSources = new List<string>();
        if (Regex.IsMatch(backend, @"CompileKernelModule\(\s*\w+\s*,\s*CompiledFusedKernels\.UniversalRowFusedCudaSource\b", RegexOptions.None, RegexTimeout))
            runtimeSources.Add(AiDotNet.Tensors.Engines.Compilation.GeneratedKernels.CompiledFusedKernels.UniversalRowFusedCudaSource);
        if (Regex.IsMatch(backend, @"CompileKernelModule\(\s*\w+\s*,\s*DevicePredicatedMaskKernels\.CudaSource\b", RegexOptions.None, RegexTimeout))
            runtimeSources.Add(AiDotNet.Tensors.Engines.Compilation.Codegen.CudaGraph.DevicePredicatedMaskKernels.CudaSource);
        // The knowledge-distillation kernels live in a CudaBackend partial (CudaBackend.KnowledgeDistillation.cs), not
        // under CUDA/Kernels.
        if (Regex.IsMatch(backend, @"CompileKernelModule\(\s*\w+\s*,\s*KnowledgeDistillationCudaSource\b", RegexOptions.None, RegexTimeout))
            runtimeSources.Add(AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.KnowledgeDistillationCudaSource);
        // \b anchors the assignment target at a word start: unanchored, (\w+) retried from every character of every
        // identifier in the whole backend and hit the 5 s budget on a loaded runner. 30 s matches the scan below.
        foreach (Match tileCall in Regex.Matches(backend,
            @"\b(\w+)\s*=\s*FusionTileLinker\.CreateCrossLayerNormResidualRopeTile\(\s*useLayerNorm:\s*(true|false)\s*\)[\s\S]{0,400}?CompileKernelModule\(\s*\w+\s*,\s*\1\.CudaDeviceFragment\b", RegexOptions.None, TimeSpan.FromSeconds(30)))
            runtimeSources.Add(AiDotNet.Tensors.Engines.Compilation.FusionTileIr.FusionTileLinker
                .CreateCrossLayerNormResidualRopeTile(tileCall.Groups[2].Value == "true").CudaDeviceFragment);
        foreach (string runtimeSource in runtimeSources)
            foreach (Match definition in Regex.Matches(runtimeSource, @"__global__[\s\S]{0,120}?\bvoid\s+(\w+)\s*\(", RegexOptions.None, RegexTimeout))
                defined.Add(definition.Groups[1].Value);
        // CudaBackend also compiles the batch-execution source it shares with HIP (#1142).
        var kernelSources = Directory.GetFiles(Path.Combine(cuda, "Kernels"), "*.cs")
            .Append(Path.Combine(cuda, "..", "BatchExecutionCudaKernels.cs"));
        // Only sources CudaBackend actually compiles define anything. CudaOctonionKernels defined four kernels the
        // backend looked up, but nothing compiled it, so a "defined in some source" check passed while every one of
        // those ops threw kernel-not-found on CUDA.
        var compiledClasses = new HashSet<string>(
            // The literal ".Get" leads the pattern (the class name is a lookbehind), so the engine jumps between ".Get"
            // occurrences instead of trying "\b\w+" at every word of ~3 MB of backend source: 2.7x faster, same 75
            // matches. The 5 s budget timed out on a contended CI runner (RegexMatchTimeoutException), so it is 30 s;
            // a catastrophic-backtracking regression still trips it.
            Regex.Matches(backend, @"(?<=\b(\w+))\.Get\w*Source\w*\s*\(", RegexOptions.None, TimeSpan.FromSeconds(30)).Select(m => m.Groups[1].Value),
            StringComparer.Ordinal);
        Assert.Contains("CudaOctonionKernels", compiledClasses);
        foreach (var file in kernelSources)
        {
            string src = File.ReadAllText(file);
            Match declared = Regex.Match(src, @"\bstatic\s+(?:partial\s+)?class\s+(\w+)", RegexOptions.None, TimeSpan.FromSeconds(5));
            if (declared.Success && !compiledClasses.Contains(declared.Groups[1].Value))
                continue;
            // The declaration frequently wraps, e.g.
            //     extern ""C"" __global__ __launch_bounds__(256)
            //     void normalize_rows_fused(
            // so this must cross newlines. A single-line pattern silently reports ~13 live kernels as
            // missing (normalize_rows_fused, mel_filterbank_apply, bispectrum_gather, ...) — a false
            // alarm that would have been "fixed" by padding the allowlist, hiding the real 8.
            foreach (Match m in Regex.Matches(src, @"__global__[\s\S]{0,120}?\bvoid\s+(\w+)\s*\("))
                defined.Add(m.Groups[1].Value);
            // Names the module registers with cuModuleGetFunction count as defined too, but only when
            // they occur in an actual GetKernelNames return table.
            foreach (string name in RegisteredKernelNames(src))
                defined.Add(name);
            // A table built in code (a loop over head-size variants, CudaGatedDeltaNetKernels) is not a literal the
            // pattern above can read: ask the compiled class itself for the names its module registers.
            if (declared.Success)
                foreach (string name in InvokedKernelNames(declared.Groups[1].Value))
                    defined.Add(name);
        }

        // Kernel sources shipped as embedded resources (Engines/DirectGpu/KernelSources) count only when
        // CudaBackend actually compiles them via KernelSourceResources.Read("...").
        string embeddedDir = Path.Combine(cuda, "..", "KernelSources");
        foreach (Match resourceMatch in Regex.Matches(backend, @"KernelSourceResources\.Read\(\s*""([^""]+)""\s*\)"))
        {
            string resourceFile = Path.Combine(embeddedDir, resourceMatch.Groups[1].Value);
            Assert.True(File.Exists(resourceFile),
                $"CudaBackend compiles embedded kernel resource '{resourceMatch.Groups[1].Value}', which is missing at '{resourceFile}'.");
            string embeddedSrc = File.ReadAllText(resourceFile);
            foreach (Match m in Regex.Matches(embeddedSrc, @"__global__[\s\S]{0,120}?\bvoid\s+(\w+)\s*\("))
                defined.Add(m.Groups[1].Value);
        }

        Assert.NotEmpty(lookedUp);
        Assert.NotEmpty(defined);

        // Every variant a family can select must be defined, not just one of them: a family holding only _r1 would pass
        // an "any member" check while headDim = 256 selects _r8. A family with no known selector is itself reported.
        var dangling = lookedUp.Where(n => !defined.Contains(n))
            .Concat(lookedUpPrefixes.SelectMany(prefix => ReachableSuffixes(prefix) is { } suffixes
                ? suffixes.Select(suffix => prefix + suffix).Where(name => !defined.Contains(name))
                : new[] { prefix + " (a lookup family with no known variant selector: add it to ReachableSuffixes)" }))
            .Distinct(StringComparer.Ordinal).OrderBy(n => n, StringComparer.Ordinal).ToList();
        var unexpected = dangling.Where(n => !KnownDangling.Contains(n)).ToList();

        Assert.True(unexpected.Count == 0,
            $"CudaBackend looks up {unexpected.Count} kernel name(s) that no CUDA source defines: " +
            $"{string.Join(", ", unexpected)}. Each throws kernel-not-found the moment its op runs and, " +
            "if a caller wraps it in a catch, degrades silently to the CPU with a correct-looking result. " +
            "Define the kernel or point the lookup at the real one — and check the ARGUMENT COUNT matches, " +
            "since a near-name with a different arity reproduces the launch-truncation class.");

        // Ratchet: entries that got fixed must be removed from KnownDangling so it cannot drift upward.
        var stale = KnownDangling.Where(n => !dangling.Contains(n)).OrderBy(n => n, StringComparer.Ordinal).ToList();
        Assert.True(stale.Count == 0,
            $"KnownDangling lists {stale.Count} name(s) that now resolve: {string.Join(", ", stale)}. " +
            "Remove them from the set — this list ratchets DOWN only.");
    }
}
#endif
