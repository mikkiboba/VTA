#!/usr/bin/env python3
"""Step 7: output-stationary VTA with on-chip, per-layer bias broadcast.

Requires the verified Step-5 module M19Q_spatial_tiling_compare.py in the same
folder. No ISA change: uses existing GEMM.RST and ALU.ADD with ACC source.

The functional VTA C++ simulator, not this script, is the final execution test.
"""

from __future__ import annotations
from asm_syntax import compact_assembly

import argparse
import json
import re
from pathlib import Path

import numpy as np
import M19Q_spatial_tiling_compare as base


def acc_layout(p: base.Plan, acc_kib: int = 128) -> tuple[int, int, int]:
    """Return [DW scratch start, PW scratch start, final ACC end)."""
    dw_scratch = p.pixels * (1 + p.go)
    pw_scratch = dw_scratch + p.gi
    end = pw_scratch + p.go
    if end > acc_kib * 1024 // base.ACC_BYTES:
        raise ValueError(
            f"Bias broadcast needs {end * base.ACC_BYTES} ACC bytes, "
            f"available {acc_kib * 1024}; reduce the tile or output channels"
        )
    if end > 1 << 11:  # VTA LOG_ACC_BUFF_DEPTH = 11 in the target config
        raise ValueError("Bias broadcast ACC UOP addresses exceed 11-bit index")
    return dw_scratch, pw_scratch, end


def replace_exact(code: str, old: str, new: str, expected: int) -> str:
    found = code.count(old)
    if found != expected:
        raise AssertionError(f"Expected {expected} occurrences, found {found}: {old!r}")
    return code.replace(old, new)


def assembly(p: base.Plan, dw_shift: int, pw_shift: int, zdw: int,
             zout: int, acc_kib: int = 128, uop_depth: int = 8192) -> str:
    """Modify the *verified* Step-5 assembly, changing only bias initialization.

    Other UOPs, GEMMs, requantization, dependency tokens and STORE stay intact.
    """
    dw_scratch, pw_scratch, _ = acc_layout(p, acc_kib)
    old_count = p.num_uops
    dw_begin = old_count
    pw_begin = dw_begin + p.gi
    new_count = pw_begin + p.go
    if new_count > uop_depth:
        raise ValueError("UOP SRAM capacity exceeded by bias init UOPs")

    code = base.assembly(p, dw_shift, pw_shift, zdw, zout)

    # Append new UOPs after the existing (already tested) UOPs, before barrier.
    # The third UOP field is irrelevant for GEMM.RST and ALU.ADD.
    extra_uops: list[str] = []
    # Consecutive DW UOPs share boundary labels.  The assembler's
    # fixed label table has MAX_LABELS=128; allocating separate begin/end
    # labels for every c_block would exceed that limit at C=512.
    #
    # The half-open range [init_dwG_begin, init_dw(G+1)_begin) still
    # selects exactly one DW UOP, without adding or changing any UOP.
    for g in range(p.gi):
        extra_uops.extend([
            f"init_dw{g}_begin:",
            f"0, {dw_scratch + g}, 0",
        ])
    extra_uops.extend(["init_dw_end:", "", "init_pw_begin:"])
    for k in range(p.go):
        extra_uops.append(f"{p.pixels + k}, {pw_scratch + k}, 0")
    extra_uops.extend(["init_pw_end:", ""])
    code = replace_exact(code, "barrier_begin:",
                         "\n".join(extra_uops) + "\nbarrier_begin:", 1)

    # One UOP DMA, now accounting for the gi+go extra UOPs.
    code = replace_exact(
        code,
        f"LOAD(UOP[0], MEM[{base.symbol('UOP_ADDR')}, {old_count}])",
        f"LOAD(UOP[0], MEM[{base.symbol('UOP_ADDR')}, {new_count}])", 1,
    )
    # The empty GEMM.RST used for ST->EX barriers must also use the new end.
    code = replace_exact(
        code,
        f"GEMM.RST(ACC[{old_count}:{old_count}])",
        f"GEMM.RST(ACC[{new_count}:{new_count}])", p.num_tiles,
    )

    # Load both sets of corrected bias vectors ONCE for the whole layer.
    start_tile = f"# Tile 1/{p.num_tiles}:"
    init_loads = (
        "# Read compact corrected biases into persistent ACC scratch (once/layer).\n"
        f"LOAD(ACC[{dw_scratch}], MEM[{base.symbol('BDW_ADDR')}, 1, {p.gi}, {p.gi}])\n"
        f"LOAD(ACC[{pw_scratch}], MEM[{base.symbol('BPW_ADDR')}, 1, {p.go}, {p.go}])\n\n"
    )
    code = replace_exact(code, start_tile, init_loads + start_tile, 1)

    # At every spatial tile: reset all PW accumulator entries, then broadcast
    # PW bias from scratch: dst=npix+k+pixel*go, src=pw_scratch+k.
    pw_uop = f"{pw_begin}:{new_count}"
    pw_old = (
        f"LOAD(ACC[{p.pixels}], MEM[{base.symbol('BPW_ADDR')}, "
        f"1, {p.pixels * p.go}, {p.pixels * p.go}])"
    )
    pw_new = "\n".join([
        "# PW init: reset target, then add a single bias vector across pixels.",
        f"FOR ({p.pixels}, 1) UOP (init_pw_begin, init_pw_end) "
        f"FACTORS({p.go}, 0, 0, 0, 0, 0)",
        f"GEMM.RST(ACC[{pw_uop}])",
        f"FOR ({p.pixels}, 1) UOP (init_pw_begin, init_pw_end) "
        f"FACTORS({p.go}, 0, 0, 0)",
        f"ALU.ADD(DST[{pw_uop}], SRC[{pw_uop}])",
    ])
    code = replace_exact(code, pw_old, pw_new, p.num_tiles)

    # For every c_block and spatial tile: reset DW accumulator vectors and
    # broadcast the block's 16 corrected biases from the persistent scratch.
    for g in range(p.gi):
        old = (
            f"LOAD(ACC[0], MEM[{base.symbol('BDW_ADDR', g * p.pixels)}, "
            f"1, {p.pixels}, {p.pixels}])"
        )
        dw_uop = f"{dw_begin + g}:{dw_begin + g + 1}"
        next_label = (
            f"init_dw{g + 1}_begin" if g + 1 < p.gi
            else "init_dw_end"
        )
        new = "\n".join([
            f"# DW init for input-channel block {g}.",
            f"FOR ({p.pixels}, 1) UOP (init_dw{g}_begin, {next_label}) "
            "FACTORS(1, 0, 0, 0, 0, 0)",
            f"GEMM.RST(ACC[{dw_uop}])",
            f"FOR ({p.pixels}, 1) UOP (init_dw{g}_begin, {next_label}) "
            "FACTORS(1, 0, 0, 0)",
            f"ALU.ADD(DST[{dw_uop}], SRC[{dw_uop}])",
        ])
        code = replace_exact(code, old, new, p.num_tiles)

    assert code.count("ALU.ADD(DST[") == 2 * p.num_tiles * (1 + p.gi)
    assert code.count("STOR(") == p.num_tiles
    assert code.count("GEMM.DIAG(") == p.num_tiles * p.gi
    assert code.count("GEMM(ACC[") == p.num_tiles * p.gi
    return code


def compact_bias_buffers(p: base.Plan, buffers: dict[str, bytes]) -> dict[str, bytes]:
    """Use one corrected INT32 bias per channel (rather than per pixel)."""
    compact = dict(buffers)
    dw = np.frombuffer(buffers["bias_dw.bin"], "<i4").reshape(p.gi, p.pixels, base.B)
    pw = np.frombuffer(buffers["bias_pw.bin"], "<i4").reshape(p.pixels, p.go, base.B)
    assert np.all(dw == dw[:, :1, :]), "DW bias not constant over pixels"
    assert np.all(pw == pw[:1, :, :]), "PW bias not constant over pixels"
    compact["bias_dw.bin"] = np.ascontiguousarray(dw[:, 0, :]).tobytes()
    compact["bias_pw.bin"] = np.ascontiguousarray(pw[0, :, :]).tobytes()
    return compact


def generate(root: Path, case: str, height: int, width: int, tile_h: int,
             tile_w: int, cin: int, cout: int, seed: int = 2026,
             zx: int = 7, zdw: int = -5, zout: int = 11,
             dw_shift: int = 3, pw_shift: int = 5, pw_mode: str = "auto",
             inp_kib: int = 32, wgt_kib: int = 256,
             acc_kib: int = 128, uop_depth: int = 8192,
             arrays: tuple[np.ndarray, ...] | None = None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case):
        raise ValueError("invalid case name")
    if any(not -128 <= z <= 127 for z in (zx, zdw, zout)):
        raise ValueError("zero-point outside INT8")
    if any(not 1 <= shift <= 15 for shift in (dw_shift, pw_shift)):
        raise ValueError("shift outside 1..15")
    p = base.make_plan(height, width, tile_h, tile_w, cin, cout,
                       pw_mode, inp_kib, wgt_kib, acc_kib, uop_depth)
    dw_scratch, pw_scratch, end = acc_layout(p, acc_kib)
    original_buffers, expected = base.tensors(
        p, seed, zx, zdw, zout, dw_shift, pw_shift, arrays=arrays)
    # This independently checks the numerical computation before changing
    # buffer representation. The hardware broadcast is separately tested.
    got = base.simulate_packed(p, original_buffers, dw_shift, pw_shift, zdw, zout)
    if not np.array_equal(got, expected):
        raise AssertionError("Step-5 packed and CPU references disagree")
    compact = compact_bias_buffers(p, original_buffers)
    code = assembly(p, dw_shift, pw_shift, zdw, zout, acc_kib, uop_depth)
    config = base.build_config(p, code)
    config["max_uops"] = p.num_uops + p.gi + p.go

    data_dir = root / "experiments/quantization" / case
    asm_path = root / "experimental/assembly/quantization" / (case + ".asm")
    data_dir.mkdir(parents=True, exist_ok=True)
    asm_path.parent.mkdir(parents=True, exist_ok=True)
    for name, blob in compact.items():
        (data_dir / name).write_bytes(blob)
    asm_path.write_text(compact_assembly(code), encoding="utf-8")
    (data_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Shape: {height}x{width}x{cin} -> {cout}; tile={tile_h}x{tile_w}; mode={p.pw_mode}")
    print(f"ACC_DW=[0:{p.pixels}), ACC_PW=[{p.pixels}:{dw_scratch})")
    print(f"Bias scratch: DW=[{dw_scratch}:{pw_scratch}), PW=[{pw_scratch}:{end})")
    print(f"ACC used: {end * 64}/{acc_kib * 1024} bytes")
    print(f"Bias payload: {len(compact['bias_dw.bin']) + len(compact['bias_pw.bin'])} B (once/layer)")
    print(f"Instructions={base.instruction_count(code)}, UOPs={config['max_uops']}")
    print("CPU / packed: PASS (hardware broadcast to be verified in VTA)")
    print(f"Expected DW MACs={p.dw_mac}, PW MACs={p.pw_mac}")
    print(f"Assembly: {asm_path.relative_to(root)}")
    print(f"Config: {(data_dir / 'config.json').relative_to(root)}")
    print("Run:")
    print(f"./run.sh {asm_path.relative_to(root)} {data_dir.relative_to(root)}/config.json --dry-run")
    print(f"./run.sh {asm_path.relative_to(root)} {data_dir.relative_to(root)}/config.json")
    return p, asm_path, data_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--case", default="Q_os_bias_small")
    ap.add_argument("--height", type=int, default=2)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--tile-h", type=int, default=2)
    ap.add_argument("--tile-w", type=int, default=2)
    ap.add_argument("--cin", type=int, default=64)
    ap.add_argument("--cout", type=int, default=32)
    ap.add_argument("--pw-mode", choices=("auto", "resident", "stream"), default="stream")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--zx", type=int, default=7)
    ap.add_argument("--zdw", type=int, default=-5)
    ap.add_argument("--zout", type=int, default=11)
    ap.add_argument("--dw-shift", type=int, default=3)
    ap.add_argument("--pw-shift", type=int, default=5)
    ap.add_argument("--inp-kib", type=int, default=32)
    ap.add_argument("--wgt-kib", type=int, default=256)
    ap.add_argument("--acc-kib", type=int, default=128)
    ap.add_argument("--uop-depth", type=int, default=8192)
    a = ap.parse_args()
    try:
        generate(a.root.resolve(), a.case, a.height, a.width, a.tile_h,
                 a.tile_w, a.cin, a.cout, a.seed, a.zx, a.zdw, a.zout,
                 a.dw_shift, a.pw_shift, a.pw_mode, a.inp_kib, a.wgt_kib,
                 a.acc_kib, a.uop_depth)
    except (ValueError, AssertionError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
