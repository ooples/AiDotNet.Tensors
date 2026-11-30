#!/usr/bin/env python3
"""Run the HIP matrix-core kernels on the CPU through a lane-level emulation of AMD's documented register layouts.

Builds scripts/ci/hip-emu/emu_tests.cpp once per target (the target macro predefined, as hiprtc does on the device),
over the module sources exactly as tools/HipSourceDump wrote them, and runs it. Each build exercises the matrix-core
path where that target has it and the scalar fallback elsewhere ("generic" defines no target). Fails on any output
outside the contract of HipMatrixCoreNumerics.

Usage: run-emulation.py --dump-dir DIR [--clang clang-20] [--targets gfx908,...,generic] [--only tuned]
"""
import argparse
import concurrent.futures
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
MODULES = {
    "AIDN_SRC_MFMA": "mfma_gemm",
    "AIDN_SRC_TUNED": "mfma_tuned",
    "AIDN_SRC_MX": "mfma_mx",
    "AIDN_SRC_WMMA": "wmma_gemm",
    "AIDN_SRC_MCORE": "matrix_core_moe_attention",
}
DEFAULT_TARGETS = "gfx908,gfx90a,gfx942,gfx950,gfx1100,gfx1201,generic"


def run(clang, src_dir, target, only, out_dir):
    exe = pathlib.Path(out_dir) / f"emu_{target}"
    cmd = [clang, "-x", "c++", "-std=c++20", "-O2", "-pthread", "-w", f"-I{HERE}"]
    if target != "generic":
        cmd.append(f"-D__{target}__")
    for macro, module in MODULES.items():
        path = pathlib.Path(src_dir) / f"{module}.hip"
        if path.is_file():
            cmd.append(f'-D{macro}="{path}"')
        elif macro != "AIDN_SRC_MCORE":
            return False, [f"FAIL {target}: {path} is missing"]
    cmd += [str(HERE / "emu_tests.cpp"), "-o", str(exe), "-lstdc++", "-lm"]
    build = subprocess.run(cmd, capture_output=True, text=True)
    if build.returncode != 0:
        return False, [f"FAIL {target}: emulator build failed"] + build.stderr.splitlines()[:20]
    proc = subprocess.run([str(exe), only], capture_output=True, text=True)
    lines = [f"[{target}] {l}" for l in proc.stdout.splitlines() if not l.startswith("ok")]
    lines += [f"[{target}] {l}" for l in proc.stderr.splitlines()[:20]]
    return proc.returncode == 0, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--clang", default="clang-20")
    ap.add_argument("--targets", default=DEFAULT_TARGETS)
    ap.add_argument("--only", default="all")
    args = ap.parse_args()
    # Every module but the CLBlast GEMM is target-independent text; take the first dumped target's copy.
    dirs = sorted(p for p in pathlib.Path(args.dump_dir).iterdir() if (p / "manifest.tsv").is_file())
    if not dirs:
        print(f"FAIL: no dump under {args.dump_dir}", file=sys.stderr)
        return 1
    targets = [t for t in args.targets.split(",") if t]
    failures = 0
    with tempfile.TemporaryDirectory() as out, concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
        for ok, lines in pool.map(lambda t: run(args.clang, dirs[0], t, args.only, out), targets):
            failures += 0 if ok else 1
            print("\n".join(lines))
    print(f"\n{len(targets)} emulated targets, {failures} failing.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
