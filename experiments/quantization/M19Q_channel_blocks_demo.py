#!/usr/bin/env python3
"""One-row output-stationary DW(3x3)+PW(1x1) VTA experiment.

This is an experimental *extension* of the validated two-block demo, not
an upgrade to the production M19Q generator.  C and K must be multiples of
16; one output row of ``width`` pixels is processed with Cb=16 and Ko=K.

Modes:
 - resident: all PW weights are loaded once into WGT SRAM
 - stream:   one Cb x K PW slice is loaded per input-channel block
 - auto:     resident if both DW and PW fit, otherwise stream

The DRAM packings differ between modes, but the CPU reference is identical.
Requires NumPy; running the emitted ASM requires the extended VTA simulator.
"""

from __future__ import annotations
from asm_syntax import compact_assembly

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

B = 16
WGT_ENTRY_BYTES = 256
INP_ENTRY_BYTES = 16
ACC_ENTRY_BYTES = 64
MAX_LOOP = (1 << 14) - 1
MAX_LOAD_DIM = (1 << 16) - 1


@dataclass(frozen=True)
class Plan:
    width: int
    cin: int
    cout: int
    gi: int
    go: int
    dw_blocks: int
    pw_mode: str
    pw_base: int
    pw_uop_count: int
    qdw_idx: int
    qpw_idx: int
    num_uops: int
    wgt_capacity: int

    @property
    def pw_load_count(self) -> int:
        return 1 if self.pw_mode == "resident" else self.gi

    @property
    def pw_load_bytes(self) -> int:
        return self.cin * self.cout if self.pw_mode == "resident" else self.gi * self.cout * B


def make_plan(width: int, cin: int, cout: int, pw_mode: str = "auto",
              inp_kib: int = 32, wgt_kib: int = 256,
              acc_kib: int = 128, uop_depth: int = 8192) -> Plan:
    if width < 1 or width > 16:
        raise ValueError("this one-row experiment requires 1 <= width <= 16")
    if cin < B or cout < B or cin % B or cout % B:
        raise ValueError("cin and cout must be positive multiples of 16")
    if pw_mode not in ("auto", "resident", "stream"):
        raise ValueError("pw_mode must be auto, resident or stream")
    gi, go = cin // B, cout // B
    dw_blocks = math.ceil(9 * cin / WGT_ENTRY_BYTES)
    wgt_capacity = wgt_kib * 1024 // WGT_ENTRY_BYTES
    resident_fits = dw_blocks + gi * go <= wgt_capacity
    mode = ("resident" if resident_fits else "stream") if pw_mode == "auto" else pw_mode
    if mode == "resident" and not resident_fits:
        raise ValueError("PW-resident mode exceeds WGT SRAM capacity")
    if dw_blocks + (gi * go if mode == "resident" else go) > wgt_capacity:
        raise ValueError("DW + PW working set exceeds WGT SRAM capacity")
    if 9 * gi > wgt_capacity:
        raise ValueError("GEMM.DIAG dense-index bounds are exceeded")
    if 3 * (width + 2) * INP_ENTRY_BYTES > inp_kib * 1024:
        raise ValueError("INP SRAM capacity exceeded")
    pw_base = width
    acc_entries = width + width * go
    if acc_entries * ACC_ENTRY_BYTES > acc_kib * 1024:
        raise ValueError("ACC SRAM capacity exceeded")
    if max(width, width * go, gi, go, 3 * (width + 2)) > MAX_LOAD_DIM:
        raise ValueError("LOAD/STORE size or loop-factor limit exceeded")
    if max(width, go) > MAX_LOOP:
        raise ValueError("GEMM loop count limit exceeded")
    pw_uops = gi * go if mode == "resident" else go
    qdw_idx = 9 * gi + pw_uops
    qpw_idx = qdw_idx + 1
    num_uops = qpw_idx + 1
    if num_uops > uop_depth:
        raise ValueError("UOP SRAM capacity exceeded")
    return Plan(width, cin, cout, gi, go, dw_blocks, mode, pw_base,
                pw_uops, qdw_idx, qpw_idx, num_uops, wgt_capacity)


def symbol(name: str, offset: int = 0) -> str:
    return f"@{name}+{offset}@" if offset else f"@{name}@"


def quant_asm(label: str, uop: int, entries: int,
              shift: int, zero_point: int) -> list[str]:
    lines = []
    for op, value in (("SHR", shift), ("ADD", zero_point),
                      ("MAX", -128), ("MIN", 127)):
        lines += [
            f"FOR ({entries}, 1) UOP ({label}_begin, {label}_end) FACTORS(1, 0, 0, 0)",
            f"ALU.{op}(DST[{uop}:{uop + 1}], {value})",
        ]
    return lines


def assembly(p: Plan, dw_shift: int, pw_shift: int,
             zdw: int, zout: int) -> str:
    width, gi, go, dw_blocks = p.width, p.gi, p.go, p.dw_blocks
    pitch = width + 2
    plane = 3 * pitch
    lines = [
        f"# One-row output-stationary C={p.cin}, K={p.cout}, Cb=16, width={width}",
        f"# PW mode: {p.pw_mode}; ACC_DW=[0:{width}), ACC_PW=[{width}:{width + width*go})",
    ]
    # DW UOPs: one nine-tap region per channel block, all referencing
    # the compact DW weight data loaded into WGT[0:dw_blocks].
    for g in range(gi):
        lines.append(f"dw{g}_begin:")
        for dy in range(3):
            for dx in range(3):
                lines.append(f"0, {dy*pitch + dx}, {g*9 + 3*dy + dx}")
        lines += [f"dw{g}_end:", ""]

    # In resident mode, each input block has distinct PW weights in SRAM.
    # In stream mode, we reuse the same PW WGT addresses and UOPs.
    if p.pw_mode == "resident":
        for g in range(gi):
            lines.append(f"pw{g}_begin:")
            for k in range(go):
                lines.append(f"{width+k}, 0, {dw_blocks + k*gi + g}")
            lines += [f"pw{g}_end:", ""]
    else:
        lines.append("pw_begin:")
        for k in range(go):
            lines.append(f"{width+k}, 0, {dw_blocks + k}")
        lines += ["pw_end:", ""]

    lines += [
        "qdw_begin:", "0, 0, 0", "qdw_end:",
        "qpw_begin:", f"{width}, 0, 0", "qpw_end:",
        "barrier_begin:", "barrier_end:", "",
        f"LOAD(UOP[0], MEM[{symbol('UOP_ADDR')}, {p.num_uops}])",
        f"LOAD(WGT[0], MEM[{symbol('DW_ADDR')}, 1, {dw_blocks}, {dw_blocks}])",
    ]
    if p.pw_mode == "resident":
        lines.append(
            f"LOAD(WGT[{dw_blocks}], MEM[{symbol('PW_ADDR')}, 1, {gi*go}, {gi*go}])"
        )
    lines += [
        # Biases are pre-expanded across positions, as in the validated demo.
        f"LOAD(ACC[{width}], MEM[{symbol('BPW_ADDR')}, 1, {width*go}, {width*go}])",
        "",
    ]

    for g in range(gi):
        lines.append(f"# Reduction block {g+1}/{gi}: channels {g*B}..{(g+1)*B-1}")
        if g:
            # The prior PW GEMM must finish reading shared INP, and (stream
            # mode) WGT, before either can be overwritten by the Load core.
            lines.append("POP(EX->LD)")
        lines += [
            f"LOAD(INP[0], MEM[{symbol('INP_ADDR', g*plane)}, 3, {pitch}, {pitch}])",
            "PUSH(LD->EX)",
        ]
        if p.pw_mode == "stream":
            lines += [
                f"LOAD(WGT[{dw_blocks}], MEM[{symbol('PW_ADDR', g*go)}, 1, {go}, {go}])",
                "PUSH(LD->EX)",
            ]
        lines += [
            # ACC loads execute in the Compute queue in this simulator.
            f"LOAD(ACC[0], MEM[{symbol('BDW_ADDR', g*width)}, 1, {width}, {width}])",
            "",
            "POP(LD->EX)",  # input ready for DW
            f"FOR ({width}, 1) UOP (dw{g}_begin, dw{g}_end) FACTORS(1, 0, 1, 0, 0, 0)",
            f"GEMM.DIAG(ACC[{9*g}:{9*(g+1)}], INP[{9*g}:{9*(g+1)}], "
            f"WGT[{9*g}:{9*(g+1)}])",
        ]
        lines += quant_asm("qdw", p.qdw_idx, width, dw_shift, zdw)
        lines += [
            f"ACC_TO_INP(INP[0], ACC[0], {width})",
        ]
        if p.pw_mode == "stream":
            lines.append("POP(LD->EX)")  # PW weights ready for GEMM
        pw_range = (f"pw{g}_begin, pw{g}_end" if p.pw_mode == "resident"
                    else "pw_begin, pw_end")
        pw_lo = 9 * gi + (g * go if p.pw_mode == "resident" else 0)
        lines += [
            f"FOR ({width}, 1) UOP ({pw_range}) FACTORS({go}, 0, 1, 0, 0, 0)",
            f"GEMM(ACC[{pw_lo}:{pw_lo+go}], INP[{pw_lo}:{pw_lo+go}], "
            f"WGT[{pw_lo}:{pw_lo+go}])",
        ]
        if g + 1 < gi:
            lines.append("PUSH(EX->LD)")
        lines.append("")

    lines += ["# PW reduction is now complete: requantize exactly once"]
    lines += quant_asm("qpw", p.qpw_idx, width * go, pw_shift, zout)
    lines += [
        "PUSH(EX->ST)",
        "POP(EX->ST)",
        f"STOR(MEM[{symbol('OUT_ADDR')}, 1, {width*go}, {width*go}], ACC[{width}])",
        "PUSH(ST->EX)", "POP(ST->EX)",
        "FOR (1, 1) UOP (barrier_begin, barrier_end)",
        f"GEMM.RST(ACC[{p.num_uops}:{p.num_uops}])",
        "FINISH", "",
    ]
    return "\n".join(lines)


def tensors(p: Plan, seed: int, zx: int, zdw: int, zout: int,
            dw_shift: int, pw_shift: int) -> tuple[dict[str, bytes], np.ndarray]:
    rng = np.random.default_rng(seed)
    width, cin, cout, gi, go = p.width, p.cin, p.cout, p.gi, p.go
    x = rng.integers(-80, 81, (1, width, cin), dtype=np.int8)
    wd = rng.integers(-10, 11, (3, 3, cin), dtype=np.int8)
    wp = rng.integers(-3, 4, (cout, cin), dtype=np.int8)
    bd = rng.integers(-200, 201, cin, dtype=np.int32)
    bp = rng.integers(-400, 401, cout, dtype=np.int32)

    # Independent mathematical CPU reference, with centered activations.
    xp = np.pad(x.astype(np.int64), ((1,1),(1,1),(0,0)), constant_values=zx)
    dw_acc = np.broadcast_to(bd.astype(np.int64), (width, cin)).copy()
    for dy in range(3):
        for dx in range(3):
            dw_acc += (xp[dy, dx:dx+width] - zx) * wd[dy,dx].astype(np.int64)
    qdw = np.clip(((dw_acc + (1 << (dw_shift-1))) >> dw_shift) + zdw,
                  -128, 127).astype(np.int8)
    pw_acc = (qdw.astype(np.int64) - zdw) @ wp.astype(np.int64).T + bp.astype(np.int64)
    expected = np.clip(((pw_acc + (1 << (pw_shift-1))) >> pw_shift) + zout,
                       -128, 127).astype(np.int8)

    # Input: [channel_block, 3 input rows including halo, width+2, 16].
    packed_x = np.full((gi, 3, width+2, B), zx, np.int8)
    for g in range(gi):
        packed_x[g,1,1:width+1] = x[0,:,g*B:(g+1)*B]

    # Compact DW: contiguous [channel_block, tap, lane], padded for dense LOAD.
    dw_packed = np.ascontiguousarray(wd.reshape(9,gi,B).transpose(1,0,2))
    dw_bytes = dw_packed.tobytes()
    dw_bytes += bytes(p.dw_blocks * WGT_ENTRY_BYTES - len(dw_bytes))

    # PW residents: [output_group, input_group, output_lane, input_lane].
    # PW streamed:   [input_group, output_group, output_lane, input_lane].
    pw4 = wp.reshape(go,B,gi,B)
    if p.pw_mode == "resident":
        pw_packed = np.ascontiguousarray(pw4.transpose(0,2,1,3))
    else:
        pw_packed = np.ascontiguousarray(pw4.transpose(2,0,1,3))

    bd_corr = bd.astype(np.int64) - zx * wd.astype(np.int64).sum((0,1))
    bd_corr += (1 << (dw_shift-1))
    bp_corr = bp.astype(np.int64) - zdw * wp.astype(np.int64).sum(1)
    bp_corr += (1 << (pw_shift-1))
    for label, bias in (("DW",bd_corr), ("PW",bp_corr)):
        if np.any((bias < -(1<<31)) | (bias > (1<<31)-1)):
            raise ValueError(f"{label} corrected biases overflow INT32")
    bd_packed = np.broadcast_to(bd_corr.reshape(gi,B)[:,None,:],
                                 (gi,width,B)).astype("<i4")
    bp_packed = np.broadcast_to(bp_corr, (width,cout)).astype("<i4")
    buffers = {
        "padded_input.bin": packed_x.tobytes(),
        "dw_weights.bin": dw_bytes,
        "pw_weights.bin": pw_packed.tobytes(),
        "bias_dw.bin": bd_packed.tobytes(),
        "bias_pw.bin": bp_packed.tobytes(),
        "expected.bin": expected.tobytes(),
    }
    return buffers, expected


def simulate_packed(p: Plan, buffers: dict[str, bytes],
                    dw_shift: int, pw_shift: int, zdw: int, zout: int) -> np.ndarray:
    """Independent array-level simulation of packed transfers and reductions."""
    width, gi, go = p.width, p.gi, p.go
    inp = np.frombuffer(buffers["padded_input.bin"], np.int8).reshape(gi,3,width+2,B)
    dw = np.frombuffer(buffers["dw_weights.bin"], np.int8)[:gi*9*B].reshape(gi,9,B)
    if p.pw_mode == "resident":
        pw = np.frombuffer(buffers["pw_weights.bin"], np.int8).reshape(go,gi,B,B)
    else:
        pw = np.frombuffer(buffers["pw_weights.bin"], np.int8).reshape(gi,go,B,B)
    bd = np.frombuffer(buffers["bias_dw.bin"], "<i4").reshape(gi,width,B)
    bp = np.frombuffer(buffers["bias_pw.bin"], "<i4").reshape(width,go,B)
    acc_pw = bp.astype(np.int64).copy()  # persists for every channel block
    for g in range(gi):
        acc_dw = bd[g].astype(np.int64).copy()  # overwritten each block
        for dy in range(3):
            for dx in range(3):
                acc_dw += (inp[g,dy,dx:dx+width].astype(np.int64) *
                           dw[g,3*dy+dx].astype(np.int64))
        dw_q = np.clip((acc_dw >> dw_shift) + zdw, -128, 127).astype(np.int8)
        pw_w = pw[:,g] if p.pw_mode == "resident" else pw[g]
        acc_pw += np.einsum("wi,koi->wko", dw_q.astype(np.int64), pw_w.astype(np.int64))
    return np.clip((acc_pw.reshape(width,p.cout) >> pw_shift) + zout,
                   -128, 127).astype(np.int8)


def build_config(p: Plan, code: str) -> dict:
    count = len(re.findall(r"^(?:LOAD\(|GEMM\.DIAG\(|GEMM\(|GEMM\.RST\(|ALU\.|ACC_TO_INP\(|STOR\(|FINISH$)",
                           code, flags=re.MULTILINE))
    return {
        "max_instructions": max(256, count + 32),
        "max_uops": p.num_uops,
        "buffers": {
            "INP_ADDR": {"memory": "INP", "file": "padded_input.bin"},
            "DW_ADDR": {"memory": "WGT", "file": "dw_weights.bin"},
            "PW_ADDR": {"memory": "WGT", "file": "pw_weights.bin"},
            "BDW_ADDR": {"memory": "ACC", "file": "bias_dw.bin"},
            "BPW_ADDR": {"memory": "ACC", "file": "bias_pw.bin"},
            "OUT_ADDR": {"memory": "OUT", "size": p.width * p.cout,
                         "expect": "expected.bin", "save": "output.bin", "dtype": "int8"},
        },
    }


def generate(root: Path, case: str, width: int, cin: int, cout: int,
             seed: int, zx: int, zdw: int, zout: int,
             dw_shift: int, pw_shift: int, pw_mode: str,
             inp_kib: int = 32, wgt_kib: int = 256,
             acc_kib: int = 128, uop_depth: int = 8192) -> tuple[Plan, Path, Path]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case):
        raise ValueError("case may only contain alphanumerics, '-' and '_'")
    if any(not (-128 <= z <= 127) for z in (zx,zdw,zout)):
        raise ValueError("zero-points must be signed INT8")
    if any(not (1 <= s <= 15) for s in (dw_shift,pw_shift)):
        raise ValueError("shifts must be within [1,15]")
    p = make_plan(width,cin,cout,pw_mode,inp_kib,wgt_kib,acc_kib,uop_depth)
    buffers, expected = tensors(p,seed,zx,zdw,zout,dw_shift,pw_shift)
    calculated = simulate_packed(p,buffers,dw_shift,pw_shift,zdw,zout)
    if not np.array_equal(calculated, expected):
        raise AssertionError("packed simulator output differs from independent CPU reference")
    code = assembly(p,dw_shift,pw_shift,zdw,zout)
    if code.count("GEMM.DIAG(") != p.gi or code.count("ACC_TO_INP(") != p.gi:
        raise AssertionError("unexpected DW instruction count")
    if code.count("GEMM(ACC[") != p.gi or code.count("STOR(") != 1:
        raise AssertionError("unexpected PW/STORE instruction count")
    if code.count(f"LOAD(WGT[{p.dw_blocks}]") != p.pw_load_count:
        raise AssertionError("unexpected PW load count")
    data_dir = root / "experiments/quantization" / case
    asm_path = root / "experimental/assembly/quantization" / f"{case}.asm"
    data_dir.mkdir(parents=True,exist_ok=True)
    asm_path.parent.mkdir(parents=True,exist_ok=True)
    for name,payload in buffers.items():
        (data_dir/name).write_bytes(payload)
    asm_path.write_text(compact_assembly(code), encoding="utf-8")
    (data_dir/"config.json").write_text(json.dumps(build_config(p,code),indent=2)+"\n")
    print(f"Shape: 1x{width}x{cin} -> {cout}, Cb=16, c_blocks={p.gi}")
    print(f"ACC_DW=[0:{width}), ACC_PW=[{width}:{width+width*p.go})")
    print(f"PW mode: {p.pw_mode}; WGT DW blocks={p.dw_blocks}; PW LOAD count={p.pw_load_count}")
    print(f"PW traffic={p.pw_load_bytes} B; DW traffic={p.dw_blocks*256} B")
    print(f"UOPs={p.num_uops}; expected DW MACs={width*cin*9}; PW MACs={width*cin*cout}")
    print("Packed layout / CPU reference: PASS")
    print(f"CPU first 16 output values: {expected.reshape(-1)[:16].tolist()}")
    print(f"Assembly: {asm_path.relative_to(root)}")
    print(f"Config: {(data_dir/'config.json').relative_to(root)}")
    print("Run:")
    print(f"./run.sh {asm_path.relative_to(root)} {data_dir.relative_to(root)}/config.json --dry-run")
    print(f"./run.sh {asm_path.relative_to(root)} {data_dir.relative_to(root)}/config.json")
    return p, asm_path, data_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.cwd())
    ap.add_argument("--case",default="Q_os_64x32_stream")
    ap.add_argument("--width",type=int,default=2)
    ap.add_argument("--cin",type=int,default=64)
    ap.add_argument("--cout",type=int,default=32)
    ap.add_argument("--pw-mode",choices=["auto","resident","stream"],default="stream")
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--zx",type=int,default=7)
    ap.add_argument("--zdw",type=int,default=-5)
    ap.add_argument("--zout",type=int,default=11)
    ap.add_argument("--dw-shift",type=int,default=3)
    ap.add_argument("--pw-shift",type=int,default=5)
    ap.add_argument("--inp-kib",type=int,default=32)
    ap.add_argument("--wgt-kib",type=int,default=256)
    ap.add_argument("--acc-kib",type=int,default=128)
    ap.add_argument("--uop-depth",type=int,default=8192)
    a = ap.parse_args()
    try:
        generate(a.root.resolve(),a.case,a.width,a.cin,a.cout,a.seed,
                 a.zx,a.zdw,a.zout,a.dw_shift,a.pw_shift,a.pw_mode,
                 a.inp_kib,a.wgt_kib,a.acc_kib,a.uop_depth)
    except (ValueError, AssertionError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
