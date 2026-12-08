#!/usr/bin/env python3
"""Sweep feasible exact-divisor spatial tiles for the VERIFIED Step-4 OS generator.

Place beside M19Q_spatial_tiling_compare.py and compare_m19q_os.py, then run:
    python3 experiments/quantization/sweep_os_tiles.py --csv /tmp/os_tile_sweep.csv

No VTA program is executed. All counts come from the emitted assembly.
The optional additive cycle *proxy* is NOT a hardware latency prediction.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import M19Q_spatial_tiling_compare as spatial
from compare_m19q_os import asm_traffic


def divisors(n: int) -> list[int]:
    if n < 1:
        raise ValueError("dimensions must be positive")
    return [d for d in range(1, n + 1) if n % d == 0]


def search_tiles(args) -> tuple[list[dict], list[dict]]:
    candidates = []
    excluded = []
    for th in divisors(args.height):
        for tw in divisors(args.width):
            try:
                plan = spatial.make_plan(
                    args.height, args.width, th, tw, args.cin, args.cout,
                    args.pw_mode, args.inp_kib, args.wgt_kib,
                    args.acc_kib, args.uop_depth,
                )
                program = spatial.assembly(
                    plan, args.dw_shift, args.pw_shift, args.zdw, args.zout
                )
                stats = asm_traffic(program)
                if stats["instructions"] > spatial.MAX_INSNS:
                    raise ValueError("instruction limit exceeded")
                dma_calls = sum(stats["loads_stores"].values())
                bytes_total = stats["dram_total"]
                # Deliberately simplistic additive proxy for sensitivity checks:
                # there is no overlap, cache latency, pipeline stalls or DMA setup model.
                proxy_cycles = (
                    bytes_total / args.bandwidth
                    + args.dma_overhead * dma_calls
                    + args.insn_overhead * stats["instructions"]
                )
                candidates.append({
                    "tile_h": th, "tile_w": tw,
                    "tiles": plan.num_tiles,
                    "mode": plan.pw_mode,
                    "dram_bytes": bytes_total,
                    "inp_bytes": stats["bytes"]["inp"],
                    "pw_bytes": stats["bytes"]["pw_w"],
                    "bias_bytes": (stats["bytes"]["acc_dw_bias"]
                                   + stats["bytes"]["acc_pw_bias"]),
                    "dma_calls": dma_calls,
                    "instructions": stats["instructions"],
                    "uops": plan.num_uops,
                    "proxy_cycles": round(proxy_cycles, 2),
                })
            except ValueError as exc:
                excluded.append({"tile_h": th, "tile_w": tw, "reason": str(exc)})
    candidates.sort(key=lambda c: (c["dram_bytes"], c["instructions"], c["dma_calls"]))
    return candidates, excluded


def dominates(a: dict, b: dict) -> bool:
    keys = ("dram_bytes", "instructions", "dma_calls")
    return (all(a[k] <= b[k] for k in keys)
            and any(a[k] < b[k] for k in keys))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--height", type=int, default=14)
    p.add_argument("--width", type=int, default=14)
    p.add_argument("--cin", type=int, default=512)
    p.add_argument("--cout", type=int, default=512)
    p.add_argument("--pw-mode", choices=("auto", "resident", "stream"), default="auto")
    p.add_argument("--inp-kib", type=int, default=32)
    p.add_argument("--wgt-kib", type=int, default=256)
    p.add_argument("--acc-kib", type=int, default=128)
    p.add_argument("--uop-depth", type=int, default=8192)
    p.add_argument("--dw-shift", type=int, default=3)
    p.add_argument("--pw-shift", type=int, default=5)
    p.add_argument("--zdw", type=int, default=-5)
    p.add_argument("--zout", type=int, default=11)
    p.add_argument("--bandwidth", type=float, default=8, help="bytes/cycle: hypothetical")
    p.add_argument("--dma-overhead", type=float, default=0, help="hypothetical cycles/DMA")
    p.add_argument("--insn-overhead", type=float, default=0, help="hypothetical cycles/instruction")
    p.add_argument("--csv", type=Path, help="write all feasible candidates")
    args = p.parse_args()
    if args.bandwidth <= 0 or args.dma_overhead < 0 or args.insn_overhead < 0:
        p.error("bandwidth must be > 0, overheads must be nonnegative")
    try:
        choices, rejected = search_tiles(args)
    except ValueError as exc:
        p.error(str(exc))
    if not choices:
        p.error("no feasible exact-divisor spatial tiling")
    frontier = [c for c in choices if not any(dominates(o, c) for o in choices)]
    print(f"Shape {args.height}x{args.width}x{args.cin}->{args.cout}; "
          f"{len(choices)} feasible, {len(rejected)} rejected")
    print("\nLowest DRAM payload (no simulated execution):")
    print(f"{'tile':>8} {'tiles':>6} {'DRAM MiB':>10} {'PW MiB':>9} "
          f"{'DMAs':>7} {'instructions':>13} {'mode':>9}")
    for c in choices[:12]:
        print(f"{c['tile_h']}x{c['tile_w']: <5} {c['tiles']:6} "
              f"{c['dram_bytes']/1048576:10.3f} {c['pw_bytes']/1048576:9.3f} "
              f"{c['dma_calls']:7} {c['instructions']:13} {c['mode']:>9}")
    print("\nPareto frontier (bytes, instructions, number of DMAs):")
    for c in frontier:
        print(f"  {c['tile_h']}x{c['tile_w']} -- {c['dram_bytes']:,} bytes, "
              f"{c['instructions']:,} instructions, {c['dma_calls']} DMAs")
    best_proxy = min(choices, key=lambda x: x["proxy_cycles"])
    print(f"\nBest under additive proxy (NOT measured cycles): "
          f"{best_proxy['tile_h']}x{best_proxy['tile_w']}, "
          f"{best_proxy['proxy_cycles']:,.1f} units")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(choices[0].keys()))
            writer.writeheader()
            writer.writerows(choices)
        print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
