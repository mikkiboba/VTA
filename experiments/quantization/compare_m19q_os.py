#!/usr/bin/env python3
"""Fair DRAM-traffic / correctness comparison: old M19Q vs 2-D output-stationary.

Usage from the VTA repository root (after copying this and
M19Q_spatial_tiling_compare.py into experiments/quantization/):

  python3 experiments/quantization/compare_m19q_os.py prepare
  ./run.sh experimental/assembly/quantization/Q_cmp_m19q.asm experiments/quantization/Q_cmp_m19q/config.json
  ./run.sh experimental/assembly/quantization/Q_cmp_os.asm experiments/quantization/Q_cmp_os/config.json
  python3 experiments/quantization/compare_m19q_os.py check

The same five NumPy arrays are passed explicitly to BOTH generators.  ASM
traffic estimates are parsed from emitted LOAD/STOR instruction payloads; they
are not cycle measurements.  'check' verifies both actual simulator outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

B = 16
ELEMENT_BYTES = {
    "UOP": 4,
    "INP": 16,
    "WGT": 256,
    "WGT_DIAG": 16,
    "ACC": 64,
    "ACC_8BIT": 64,   # simulator counts 64B entries for ACC_8BIT
}

LOAD_RE = re.compile(r"^\s*LOAD\(\s*([A-Z_0-9]+)\[\d+\]\s*,\s*MEM\[([^\]]+)\]\s*\)\s*$", re.M)
STORE_RE = re.compile(r"^\s*STOR\(\s*MEM\[([^\]]+)\]\s*,\s*ACC\[\d+\]\s*\)\s*$", re.M)
INSN_RE = re.compile(r"^\s*(?:LOAD\(|STOR\(|GEMM(?:\.DIAG|\.RST)?\(|ALU\.[A-Z]+\(|ACC_TO_INP\(|FINISH\s*$)", re.M)


def load_module(name: str, path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing generator: {path}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def payload_size(mem: str) -> int:
    fields = [v.strip() for v in mem.split(",")]
    if len(fields) == 2:  # MEM[addr, x_size]
        return int(fields[1])
    if len(fields) == 4:  # MEM[addr, y_size, x_size, x_stride]
        return int(fields[1]) * int(fields[2])
    raise ValueError(f"Unsupported MEM syntax in traffic parser: {mem}")


def asm_traffic(code: str) -> dict:
    traffic = {k: 0 for k in ("uop", "inp", "dw_w", "pw_w", "acc_dw_bias", "acc_pw_bias", "acc_other", "out")}
    counts = {k: 0 for k in traffic}
    for match in LOAD_RE.finditer(code):
        memtype, memspec = match.groups()
        if memtype not in ELEMENT_BYTES:
            raise ValueError(f"Unknown LOAD memory type: {memtype}")
        if memtype == "UOP":
            category = "uop"
        elif memtype == "INP":
            category = "inp"
        elif memtype in ("WGT", "WGT_DIAG"):
            category = "dw_w" if "DW_ADDR" in memspec else "pw_w"
        elif "BDW_ADDR" in memspec:
            category = "acc_dw_bias"
        elif "BPW_ADDR" in memspec:
            category = "acc_pw_bias"
        else:
            category = "acc_other"
        traffic[category] += payload_size(memspec) * ELEMENT_BYTES[memtype]
        counts[category] += 1
    for match in STORE_RE.finditer(code):
        traffic["out"] += payload_size(match.group(1)) * B
        counts["out"] += 1
    return {
        "bytes": traffic,
        "loads_stores": counts,
        "dram_total": sum(traffic.values()),
        "weight_total": traffic["dw_w"] + traffic["pw_w"],
        "instructions": len(INSN_RE.findall(code)),
        "gemm_diag": len(re.findall(r"^\s*GEMM\.DIAG\(", code, re.M)),
        "gemm": len(re.findall(r"^\s*GEMM\(", code, re.M)),
        "alu": len(re.findall(r"^\s*ALU\.", code, re.M)),
        "a2i": len(re.findall(r"^\s*ACC_TO_INP\(", code, re.M)),
    }


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def print_table(b_stats: dict, s_stats: dict) -> None:
    labels = {
        "uop": "UOP",
        "inp": "Input INP",
        "dw_w": "Pesi DW",
        "pw_w": "Pesi PW",
        "acc_dw_bias": "Bias DW in ACC",
        "acc_pw_bias": "Bias PW in ACC",
        "acc_other": "Altri LOAD ACC",
        "out": "Output STOR",
    }
    print("\nTRAFFICO DRAM DA ISTRUZIONI GENERATE (payload, non cicli)")
    print(f"{'Categoria':22} {'M19Q byte':>13} {'Output-stationary byte':>24} {'M19Q #':>8} {'OS #':>8}")
    print("-" * 80)
    for key, label in labels.items():
        print(f"{label:22} {b_stats['bytes'][key]:13,d} {s_stats['bytes'][key]:24,d} "
              f"{b_stats['loads_stores'][key]:8d} {s_stats['loads_stores'][key]:8d}")
    print("-" * 80)
    print(f"{'Totale':22} {b_stats['dram_total']:13,d} {s_stats['dram_total']:24,d}")
    print(f"{'Istruzioni':22} {b_stats['instructions']:13d} {s_stats['instructions']:24d}")
    print(f"{'MiB totali':22} {b_stats['dram_total']/1048576:13.3f} {s_stats['dram_total']/1048576:24.3f}")
    ratio = (b_stats['dram_total'] - s_stats['dram_total']) / b_stats['dram_total'] * 100
    print(f"Riduzione payload DRAM: {ratio:.2f}%")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("phase", choices=("prepare", "check"))
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--baseline-generator", type=Path, help="filename/path of M19Q generator")
    cli.add_argument("--baseline-case", default="Q_cmp_m19q")
    cli.add_argument("--os-case", default="Q_cmp_os")
    cli.add_argument("--height", type=int, default=14)
    cli.add_argument("--width", type=int, default=14)
    cli.add_argument("--cin", type=int, default=512)
    cli.add_argument("--cout", type=int, default=512)
    cli.add_argument("--tile-h", type=int, default=7)
    cli.add_argument("--tile-w", type=int, default=7)
    cli.add_argument("--seed", type=int, default=2026)
    cli.add_argument("--pw-mode", choices=("auto", "resident", "stream"), default="auto")
    cli.add_argument("--zx", type=int, default=7)
    cli.add_argument("--zdw", type=int, default=-5)
    cli.add_argument("--zout", type=int, default=11)
    cli.add_argument("--dw-shift", type=int, default=3)
    cli.add_argument("--pw-shift", type=int, default=5)
    cli.add_argument("--compare-json", default="experiments/quantization/Q_cmp_report.json")
    a = cli.parse_args()

    root = a.root.resolve()
    if not (root / "run.sh").is_file():
        cli.error(f"not a VTA repository root: {root}")
    for n in ("baseline_case", "os_case"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", getattr(a, n)):
            cli.error(f"{n} must be a simple filename")
    if a.baseline_case == a.os_case:
        cli.error("the two case names must differ")

    base_dir = root / "experiments/quantization" / a.baseline_case
    os_dir = root / "experiments/quantization" / a.os_case
    base_asm = root / "experimental/assembly/quantization" / (a.baseline_case + ".asm")
    os_asm = root / "experimental/assembly/quantization" / (a.os_case + ".asm")
    report_path = root / a.compare_json

    if a.phase == "prepare":
        gen_path = a.baseline_generator
        if gen_path is None:
            candidate = root / "experiments/quantization/M19Q_allInSRAM_data_gen.py"
            if not candidate.is_file():
                candidate = root / "experiments/quantization/M19Q_data_gen.py"
            gen_path = candidate
        elif not gen_path.is_absolute():
            gen_path = root / gen_path
        base = load_module("vta_cmp_baseline", gen_path)
        os = load_module("vta_cmp_spatial", root / "experiments/quantization/M19Q_spatial_tiling_compare.py")

        hw = base.Hardware.from_repo(root)
        b_plan = base.make_plan(a.height, a.width, a.cin, a.cout, hw)
        os_plan = os.make_plan(a.height, a.width, a.tile_h, a.tile_w, a.cin, a.cout,
                               a.pw_mode, hw.inp_bytes // 1024, hw.wgt_bytes // 1024,
                               hw.acc_bytes // 1024, hw.uop_blocks)
        rng = np.random.default_rng(a.seed)
        # ONE set of numerical input tensors, shared explicitly by the generators.
        arrays = (
            rng.integers(-80, 81, (a.height, a.width, a.cin), dtype=np.int8),
            rng.integers(-10, 11, (3, 3, a.cin), dtype=np.int8),
            rng.integers(-3, 4, (a.cout, a.cin), dtype=np.int8),
            rng.integers(-200, 201, a.cin, dtype=np.int32),
            rng.integers(-400, 401, a.cout, dtype=np.int32),
        )
        quant_args = SimpleNamespace(zx=a.zx, zdw=a.zdw, zout=a.zout,
                                     dw_shift=a.dw_shift, pw_shift=a.pw_shift)
        base_dir.mkdir(parents=True, exist_ok=True)
        base_asm.parent.mkdir(parents=True, exist_ok=True)
        base.prepare_buffers(b_plan, arrays, quant_args, base_dir)
        b_code = base.assemble(b_plan, a.dw_shift, a.pw_shift, a.zdw, a.zout)
        base_asm.write_text(b_code, encoding="utf-8")
        (base_dir / "config.json").write_text(json.dumps(base.build_config(b_plan), indent=2) + "\n")
        os.generate(root, a.os_case, a.height, a.width, a.tile_h, a.tile_w,
                    a.cin, a.cout, a.seed, a.zx, a.zdw, a.zout,
                    a.dw_shift, a.pw_shift, a.pw_mode,
                    hw.inp_bytes // 1024, hw.wgt_bytes // 1024,
                    hw.acc_bytes // 1024, hw.uop_blocks, arrays=arrays)
        for p in (base_dir / "output.bin", os_dir / "output.bin"):
            p.unlink(missing_ok=True)  # prevent stale outputs from passing 'check'
        if (base_dir / "expected.bin").read_bytes() != (os_dir / "expected.bin").read_bytes():
            raise AssertionError("the two CPU reference output files are not identical")
        print("\nSHARED TENSORS: both generators received the very same five NumPy arrays")
        print("REFERENCE: both expected.bin files are bit-for-bit identical")
    else:
        if not base_asm.is_file() or not os_asm.is_file():
            cli.error("missing assembly files: run 'prepare' first")

    b_stats = asm_traffic(base_asm.read_text(encoding="utf-8"))
    s_stats = asm_traffic(os_asm.read_text(encoding="utf-8"))
    if b_stats["bytes"]["out"] != a.height * a.width * a.cout:
        raise AssertionError("baseline STORE payload does not equal output tensor size")
    if s_stats["bytes"]["out"] != a.height * a.width * a.cout:
        raise AssertionError("OS STORE payload does not equal output tensor size")
    print_table(b_stats, s_stats)

    if a.phase == "check":
        baseline_expected = (base_dir / "expected.bin").read_bytes()
        os_expected = (os_dir / "expected.bin").read_bytes()
        if baseline_expected != os_expected:
            raise AssertionError("CPU references differ; cannot compare these runs fairly")
        for name, d in (("M19Q", base_dir), ("output-stationary", os_dir)):
            output_file = d / "output.bin"
            if not output_file.is_file():
                raise FileNotFoundError(f"missing {output_file}: execute both programs with ./run.sh first")
            if output_file.read_bytes() != baseline_expected:
                raise AssertionError(f"FAIL: {name} simulator output differs from shared CPU reference")
            print(f"PASS: {name} simulator output matches the common CPU reference ({len(baseline_expected)} bytes)")
        if (base_dir / "output.bin").read_bytes() != (os_dir / "output.bin").read_bytes():
            raise AssertionError("FAIL: the two simulator outputs differ")
        print("PASS: M19Q and output-stationary simulator outputs are identical")

    report = {
        "phase": a.phase,
        "shape": {"h": a.height, "w": a.width, "cin": a.cin, "cout": a.cout,
                  "tile_h": a.tile_h, "tile_w": a.tile_w},
        "quant": {"zx": a.zx, "zdw": a.zdw, "zout": a.zout,
                  "dw_shift": a.dw_shift, "pw_shift": a.pw_shift},
        "expected_sha256": file_digest(base_dir / "expected.bin"),
        "baseline": b_stats, "output_stationary": s_stats,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {report_path.relative_to(root)}")
    if a.phase == "prepare":
        for name, asm, d in (("M19Q", base_asm, base_dir), ("OS", os_asm, os_dir)):
            print(f"{name} run: ./run.sh {asm.relative_to(root)} {d.relative_to(root)}/config.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, AssertionError, FileNotFoundError) as err:
        raise SystemExit(f"ERROR: {err}")
