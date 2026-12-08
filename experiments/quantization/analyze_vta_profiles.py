#!/usr/bin/env python3
"""Compare three functional-VTA profiler files with byte-for-byte output checks.

Example:
 python3 experiments/quantization/analyze_vta_profiles.py \\
   --root . --cases M19Q=Q_cmp_m19q OS=Q_cmp_os BIAS=Q_os_bias_14x14_512
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

BYTES = ("inp_load_nbytes", "wgt_load_nbytes", "acc_load_nbytes", "uop_load_nbytes", "out_store_nbytes")
COUNTERS = ("gemm_counter", "alu_counter", "dense_mac_counter", "diag_mac_counter")


def load_case(root: Path, label: str, subdir: str) -> dict:
    d = (root / "experiments/quantization" / subdir).resolve()
    try:
        profile = json.loads((d / "vta_profile.json").read_text(encoding="utf-8"))
        expected = (d / "expected.bin").read_bytes()
        output = (d / "output.bin").read_bytes()
    except FileNotFoundError as e:
        raise ValueError(f"{label}: missing {e.filename}: run ./run.sh without --dry-run") from e
    if expected != output:
        raise ValueError(f"{label}: output.bin does not match expected.bin")
    keys = BYTES + COUNTERS
    missing = [k for k in keys if k not in profile]
    if missing:
        raise ValueError(f"{label}: missing profiler counters {missing}")
    if any(not isinstance(profile[k], int) or profile[k] < 0 for k in keys):
        raise ValueError(f"{label}: invalid profiler values")
    return {"label": label, "subdir": subdir, "profile": profile,
            "bytes_total": sum(profile[k] for k in BYTES), "reference": expected}


def analyze(root: Path, specs: list[str]) -> list[dict]:
    if len(specs) < 2:
        raise ValueError("Please specify at least two cases")
    cases = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError("Case must have the form NAME=directory_name")
        label, folder = spec.split("=", 1)
        if not label or not folder or Path(folder).name != folder:
            raise ValueError("Invalid case name or directory")
        cases.append(load_case(root, label, folder))
    if len({c["label"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case labels")
    for other in cases[1:]:
        if cases[0]["reference"] != other["reference"]:
            raise ValueError("CPU reference files differ across cases: cannot compare fairly")
    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--cases", nargs="+", required=True, metavar="NAME=DIR")
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()
    try:
        cases = analyze(args.root.resolve(), args.cases)
    except ValueError as exc:
        ap.error(str(exc))

    baseline = cases[0]["bytes_total"]
    print("\nMeasured by the functional simulator (NOT clock cycles)")
    print(f"{'case':12} {'DRAM bytes':>12} {'MiB':>8} {'saved %':>9} {'ALU vectors':>14} {'GEMM microops':>14}")
    rows = []
    for c in cases:
        p = c["profile"]
        saved = 100.0 * (baseline - c["bytes_total"]) / baseline if baseline else 0.0
        print(f"{c['label']:12} {c['bytes_total']:12,d} {c['bytes_total']/1048576:8.3f} {saved:9.2f} {p['alu_counter']:14,d} {p['gemm_counter']:14,d}")
        rows.append({"case": c["label"], "bytes_total": c["bytes_total"],
                     "saving_percent_vs_first": round(saved, 4),
                     **{k: p[k] for k in BYTES + COUNTERS}})
    print(f"PASS: {len(cases)} simulator outputs match the same CPU reference ({len(cases[0]['reference']):,} bytes)")
    print("ALU/GEMM counters are simulator operation counts, NOT latency or measured cycles.")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
