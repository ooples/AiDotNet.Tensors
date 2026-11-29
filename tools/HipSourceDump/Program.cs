// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Usage: HipSourceDump <output dir> <gfx target>[,<gfx target>...]
// Writes <output dir>/<target>/<module>.hip for every module HipBackend compiles (HipBackend.EnumerateKernelSources) and
// <output dir>/<target>/manifest.tsv: module, fast-math flag (0/1), comma-separated kernel names.
using System;
using System.IO;
using System.Text;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;

internal static class Program
{
    private static int Main(string[] args)
    {
        if (args.Length != 2)
        {
            Console.Error.WriteLine("usage: HipSourceDump <output dir> <gfx target>[,<gfx target>...]");
            return 2;
        }

        var utf8 = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        foreach (string target in args[1].Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries))
        {
            string dir = Path.Combine(args[0], target);
            Directory.CreateDirectory(dir);
            var manifest = new StringBuilder();
            var entries = HipBackend.EnumerateKernelSources(target);
            foreach (var entry in entries)
            {
                File.WriteAllText(Path.Combine(dir, entry.Module + ".hip"), entry.Source.Replace("\r\n", "\n"), utf8);
                manifest.Append(entry.Module).Append('\t').Append(entry.UseFastMath ? '1' : '0').Append('\t')
                    .Append(string.Join(",", entry.KernelNames)).Append('\n');
            }

            File.WriteAllText(Path.Combine(dir, "manifest.tsv"), manifest.ToString(), utf8);
            Console.WriteLine($"{target}: {entries.Count} modules");
        }

        return 0;
    }
}
