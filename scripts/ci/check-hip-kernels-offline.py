#!/usr/bin/env python3
"""Compile the HIP kernel sources offline for AMD targets, without an AMD GPU.

hiprtc compiles these sources at runtime on the user's device. A source that does not compile for a target leaves
every kernel in that module missing there, and nothing in CI runs on AMD hardware to notice.

Two source sets:

* --dump-dir DIR (the CI gate): the modules exactly as HipBackend hands them to hiprtc, written by tools/HipSourceDump
  (HipBackend.EnumerateKernelSources: the same source builders the compile sites call, after
  HipKernelSourceCompatibility.Prepare, per target). This covers the sources assembled at runtime as well. Each module
  is compiled for its target with the backend's fast-math setting, every kernel the backend looks up must be defined in
  the output, and every literal __global__ kernel in the HIP sources must belong to some dumped module.
* otherwise: each self-contained source (a C# verbatim string `return @"...";` or `=> @"...";` containing a __global__
  kernel) extracted from the HIP backend files; runtime-assembled sources are listed as not covered.

Both compile device-only with clang, the way hiprtc sees the source (HIP runtime and fp16 headers implicitly
included), and fail on any error. Matrix-core modules must also emit their matrix instructions on the targets that
have them (MATRIX_REQUIREMENTS), so a preprocessor guard that silently drops the matrix-core path fails the gate
instead of shipping scalar code.

Host data-model pass (--dump-dir mode, DATA_MODEL_MODULES): HIP on a Windows host compiles device code with the
host's LLP64 data model, where `long` is 32 bits; Linux is LP64. Each listed module is compiled twice with the minimal
runtime prelude scripts/ci/hip-llp64/hip_llp64_prelude.h (the Linux HIP headers static_assert LP64), once with
-aux-triple x86_64-pc-windows-msvc and once with x86_64-unknown-linux-gnu, and the two device assemblies must be
identical. Code whose meaning depends on sizeof(long), such as packing bytes into a `long` with shifts past 31 (UB on
LLP64), changes codegen and fails here.

Usage: check-hip-kernels-offline.py [--clang clang-20] [--rocm-path /usr] [--targets gfx908,...] [--dump-dir DIR]
"""
import argparse
import concurrent.futures
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HIP_DIR = ROOT / "src" / "AiDotNet.Tensors" / "Engines" / "DirectGpu" / "HIP"
CDNA = ("gfx908", "gfx90a", "gfx940", "gfx941", "gfx942", "gfx950")
CDNA3_PLUS = ("gfx940", "gfx941", "gfx942", "gfx950")
RDNA_WMMA = ("gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1200", "gfx1201")
DEFAULT_TARGETS = "gfx908,gfx90a,gfx942,gfx950,gfx1030,gfx1100,gfx1151,gfx1200,gfx1201"
LLP64_PRELUDE = ROOT / "scripts" / "ci" / "hip-llp64" / "hip_llp64_prelude.h"
# Self-contained modules (no HIP header beyond the prelude) checked for host data-model independence.
DATA_MODEL_MODULES = ("mfma_tuned", "mfma_mx", "wmma_gemm", "matrix_core_moe_attention")
HOST_TRIPLES = (("x86_64-pc-windows-msvc", 4), ("x86_64-unknown-linux-gnu", 8))

# (module or static-source key, targets, instruction regex). The static mode keys a source "<file stem>.<method>".
MATRIX_REQUIREMENTS = [
    ("mfma_gemm", CDNA, r"v_mfma"),
    ("HipMfmaKernel.GetMfmaSource", CDNA, r"v_mfma"),
    ("mfma_tuned", CDNA, r"v_mfma_f32_32x32x2_?f32"),
    ("mfma_tuned", CDNA, r"v_mfma_f32_32x32x8_?f16"),
    ("mfma_tuned", ("gfx90a",) + CDNA3_PLUS, r"v_mfma_f32_32x32x8_?bf16"),
    ("mfma_tuned", CDNA3_PLUS, r"v_mfma_f32_32x32x16_fp8_fp8"),
    ("HipMfmaTunedKernel.GetSource", CDNA, r"v_mfma_f32_32x32x2_?f32"),
    ("HipMfmaTunedKernel.GetSource", CDNA3_PLUS, r"v_mfma_f32_32x32x16_fp8_fp8"),
    ("mfma_mx", ("gfx950",), r"v_mfma_scale_f32_32x32x64_f8f6f4"),
    ("HipMfmaMxKernel.GetSource", ("gfx950",), r"v_mfma_scale_f32_32x32x64_f8f6f4"),
    ("wmma_gemm", RDNA_WMMA, r"v_wmma_f32_16x16x16_f16"),
    ("wmma_gemm", RDNA_WMMA, r"v_wmma_f32_16x16x16_bf16"),
    ("HipWmmaKernel.GetSource", RDNA_WMMA, r"v_wmma_f32_16x16x16_f16"),
    ("matrix_core_moe_attention", CDNA, r"v_mfma"),
    ("HipMatrixCoreMoeAttentionKernels.GetSource", CDNA, r"v_mfma"),
]

VERBATIM = re.compile(r'(\w+)\s*\(\)\s*(?:=>\s*@"((?:[^"]|"")*)"\s*;|\{\s*(?://[^\n]*\n\s*)*return\s+@"((?:[^"]|"")*)"\s*;)', re.S)
ANY_VERBATIM = re.compile(r'(?:return|=>)\s*@"((?:[^"]|"")*)"\s*;', re.S)
GLOBAL_KERNEL = re.compile(r'__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z_]\w*)\s*\(')


def extract():
    sources, dynamic = [], []
    for path in sorted(HIP_DIR.rglob("*.cs")):
        text = path.read_text(encoding="utf-8")
        found = False
        named = {m.start(): m for m in VERBATIM.finditer(text)}
        for i, m in enumerate(ANY_VERBATIM.finditer(text)):
            body = m.group(1).replace('""', '"')
            if "__global__" not in body:
                continue
            found = True
            method = next((n.group(1) for n in named.values() if n.start() <= m.start() < n.end()), f"source{i}")
            sources.append((f"{path.stem}.{method}", body, True, []))
        if not found and "__global__" in text:
            dynamic.append(path.relative_to(ROOT).as_posix())
    return sources, dynamic


def load_dump(dump_dir, target):
    tdir = pathlib.Path(dump_dir) / target
    manifest = tdir / "manifest.tsv"
    if not manifest.is_file():
        raise SystemExit(f"FAIL: {manifest} is missing; run tools/HipSourceDump for {target}")
    sources = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        module, fast, names = (line.split("\t") + ["", ""])[:3]
        body = (tdir / f"{module}.hip").read_text(encoding="utf-8")
        sources.append((module, body, fast == "1", [n for n in names.split(",") if n]))
    return sources


def compile_one(clang, rocm_path, target, body, fast_math):
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "k.hip"
        asm = pathlib.Path(tmp) / "k.s"
        src.write_text(body, encoding="utf-8", newline="\n")
        cmd = [clang, "-x", "hip", f"--offload-arch={target}", "--cuda-device-only", "-nogpulib",
               f"--rocm-path={rocm_path}", "-include", "hip/hip_runtime.h", "-include", "hip/hip_fp16.h",
               "-O3", "-S", "-o", str(asm), str(src)]
        if fast_math:
            cmd.insert(-4, "-ffast-math")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            errors = [l for l in proc.stderr.splitlines() if "error" in l]
            return False, "", errors[:8] or proc.stderr.splitlines()[-8:]
        return True, asm.read_text(encoding="utf-8", errors="replace"), []


def compile_prelude(clang, target, body, fast_math, host_triple, sizeof_long):
    """Device-only compile against the minimal prelude with an explicit host aux-triple (no HIP headers)."""
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "k.hip"
        asm = pathlib.Path(tmp) / "k.s"
        src.write_text(body, encoding="utf-8", newline="\n")
        cmd = [clang, "-x", "hip", f"--offload-arch={target}", "--cuda-device-only", "-nogpulib", "-nogpuinc",
               "-cuid=aidn-data-model", "-Xclang", "-aux-triple", "-Xclang", host_triple,
               f"-DAIDN_EXPECT_SIZEOF_LONG={sizeof_long}", "-include", str(LLP64_PRELUDE),
               "-O3", "-S", "-o", str(asm), str(src)]
        if fast_math:
            cmd.insert(-4, "-ffast-math")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            errors = [l for l in proc.stderr.splitlines() if "error" in l]
            return False, "", errors[:8] or proc.stderr.splitlines()[-8:]
        text = asm.read_text(encoding="utf-8", errors="replace")
        return True, "\n".join(l for l in text.splitlines() if not re.match(r"\s*\.(ident|file)\b", l)), []


def check_data_model(clang, target, key, body, fast_math):
    label = f"{key} {target} [host data model]"
    outputs = []
    for triple, sizeof_long in HOST_TRIPLES:
        ok, text, errors = compile_prelude(clang, target, body, fast_math, triple, sizeof_long)
        if not ok:
            return False, [f"FAIL {label} ({triple})"] + [f"    {e}" for e in errors]
        outputs.append(text)
    if outputs[0] != outputs[1]:
        a, b = outputs[0].splitlines(), outputs[1].splitlines()
        first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        return False, [f"FAIL {label}: device code differs between LLP64 (Windows) and LP64 (Linux) hosts; a `long` "
                       f"is probably used where a fixed-width type is meant (first difference at asm line {first + 1})"]
    return True, [f"ok   {label}"]


def check(clang, rocm_path, target, key, body, fast_math, kernel_names):
    ok, text, errors = compile_one(clang, rocm_path, target, body, fast_math)
    label = f"{key} {target}"
    if not ok:
        return False, [f"FAIL {label}"] + [f"    {e}" for e in errors]
    problems, notes = [], []
    for req_key, req_targets, pattern in MATRIX_REQUIREMENTS:
        if req_key == key and target in req_targets:
            count = len(re.findall(pattern, text))
            if count == 0:
                problems.append(f"compiled but emitted no {pattern} instructions")
            else:
                notes.append(f"{pattern}: {count}")
    defined = set(re.findall(r"^\s*\.globl\s+(\S+)", text, re.M))
    missing = [n for n in kernel_names if n not in defined]
    if missing:
        problems.append("kernels the backend looks up are not defined: " + ", ".join(missing[:10]))
    if problems:
        return False, [f"FAIL {label}: {p}" for p in problems]
    return True, [f"ok   {label}" + (f" ({'; '.join(notes)})" if notes else "")]


def literal_kernels():
    """Literal __global__ kernel names in the HIP backend sources, by file."""
    found = {}
    for path in sorted(HIP_DIR.rglob("*.cs")):
        names = set(GLOBAL_KERNEL.findall(path.read_text(encoding="utf-8")))
        if names:
            found[path.relative_to(ROOT).as_posix()] = names
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clang", default="clang-20")
    ap.add_argument("--rocm-path", default="/usr")
    ap.add_argument("--targets", default=DEFAULT_TARGETS)
    ap.add_argument("--dump-dir", default=None, help="tools/HipSourceDump output; covers runtime-assembled sources")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = ap.parse_args()
    targets = [t for t in args.targets.split(",") if t]

    jobs, model_jobs, dynamic, failures = [], [], [], 0
    if args.dump_dir:
        dumped_text = ""
        for target in targets:
            sources = load_dump(args.dump_dir, target)
            for key, body, fast, names in sources:
                jobs.append((target, key, body, fast, names))
                dumped_text += body
                if key in DATA_MODEL_MODULES:
                    model_jobs.append((target, key, body, fast))
        if not any(k == "mfma_gemm" for _, k, _, _, _ in jobs):
            print("FAIL: the MFMA GEMM module is not in the dump", file=sys.stderr)
            return 1
        absent = sorted(set(DATA_MODEL_MODULES) - {k for _, k, _, _ in model_jobs})
        if absent:
            print(f"FAIL: data-model modules not in the dump: {', '.join(absent)}", file=sys.stderr)
            return 1
        # Every literal kernel in the HIP sources belongs to a module the backend compiles.
        for file, names in literal_kernels().items():
            orphans = sorted(n for n in names if not re.search(r"\b" + re.escape(n) + r"\s*\(", dumped_text))
            if orphans:
                failures += 1
                print(f"FAIL {file}: kernels in no dumped module: {', '.join(orphans[:10])}")
    else:
        sources, dynamic = extract()
        if not any(k == "HipMfmaKernel.GetMfmaSource" for k, _, _, _ in sources):
            print("FAIL: the MFMA GEMM source was not found; update MATRIX_REQUIREMENTS", file=sys.stderr)
            return 1
        jobs = [(t, k, b, f, n) for k, b, f, n in sources for t in targets]

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(check, args.clang, args.rocm_path, t, k, b, f, n) for t, k, b, f, n in jobs]
        futures += [pool.submit(check_data_model, args.clang, t, k, b, f) for t, k, b, f in model_jobs]
        for fut in futures:
            ok, lines = fut.result()
            failures += 0 if ok else 1
            for line in lines:
                print(line)

    print(f"\n{len(jobs)} compiles + {len(model_jobs)} host data-model checks ({len(targets)} targets), "
          f"{failures} failure(s).")
    if dynamic:
        print("Not covered (sources assembled at runtime; pass --dump-dir to cover them):")
        for d in dynamic:
            print(f"    {d}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
