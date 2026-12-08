#!/usr/bin/env python3
"""Generate quantized VTA depthwise 3x3 + pointwise 1x1 programs for variable shapes.

Scope: one batch; HWC signed INT8; symmetric INT8 weights; INT32 biases;
stride 1, same padding; power-of-two per-tensor requantization; C_in/C_out
multiples of 16. The generated assembly is for the extended VTA simulator.

The generator plans tiles using the hardware limits reported by vta_config.py.
A reference CPU implementation uses independently centered activations.
"""

from __future__ import annotations
from asm_syntax import compact_assembly

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("M19-Q requires NumPy: install it in the generator Python environment") from exc


B               = 16
TAPS            = 9
LANES_IN        = LANES_OUT = 16
MAX_ITER        = (1 << 14) - 1
MAX_MEM_SIZE    = (1 << 16) - 1
MAX_INSN        = 65536


@dataclass(frozen=True)
class Hardware:
    inp_blocks: int
    wgt_blocks: int
    acc_blocks: int
    uop_blocks: int

    inp_bytes:  int
    wgt_bytes:  int
    acc_bytes:  int

    @classmethod
    def from_repo(cls, root: Path) -> Hardware:
        cfg: Path = root / "experimental/vta_diag/vta-hw/config/vta_config.py"
        if not cfg.is_file():
            raise ValueError(f"Missing VTA configuration: {cfg}")

        output: str = subprocess.check_output([sys.executable, str(cfg), "--defs"], text=True)
        defs:   dict = dict((k, int(v)) for k, v in re.findall(r"-D(VTA_LOG_\w+)=(\d+)", output))

        def power(name: str) -> int:
            return 1 << defs["VTA_LOG_" + name]

        batch, block_in, block_out = power("BATCH"), power("BLOCK_IN"), power("BLOCK_OUT")
        widths = (power("INP_WIDTH"), power("WGT_WIDTH"), power("OUT_WIDTH"), power("ACC_WIDTH"))
        if (batch, block_in, block_out, widths) != (1, 16, 16, (8, 8, 8, 32)):
            raise ValueError('''M19-Q generatore requires BATCH=1, BLOCK_IN=16,
                BLOCK_OUT=16, INP=8 bit, WGT=8 bit, OUT=8 bit, ACC=32 bit''')

        inp: int = power("INP_BUFF_SIZE")
        wgt: int = power("WGT_BUFF_SIZE")
        acc: int = power("ACC_BUFF_SIZE")
        return cls(inp // 16, wgt // 256, acc // 64, power("UOP_BUFF_SIZE") // 4, inp, wgt, acc)


@dataclass(frozen=True)
class Plan:
    h:                      int
    w:                      int
    cin:                    int
    cout:                   int
    gin:                    int
    gout:                   int
    tile:                   int
    padded_w:               int
    dw_wgt_blocks:          int
    pw_groups_per_chunk:    int
    chunks:                 tuple[tuple[int, int], ...]
    pw_acc_base:            int
    dw_uop:                 tuple[int, int]
    pw_uops:                tuple[tuple[int, int], ...]
    dw_quant_uop:           tuple[int, int]
    pw_quant_uop:           tuple[int, int]
    uop_count:              int
    num_tiles:              int
    instruction_count:      int
    pw_resident:            bool


def make_plan(h: int, w: int, cin: int, cout: int, hw: Hardware,
              pw_resident: bool = False) -> Plan:
    if min(h, w, cin, cout) <= 0:
        raise ValueError("Height, width, and channels must be positive.")
    if cin % 16 or cout % 16:
        raise ValueError("C_in and C_out must be multples of 16 (excluding channel padding).")

    gi, go = cin // 16, cout // 16
    dw_blocks = math.ceil(cin * TAPS / 256)

    # Current GEMM.DIAG sim_driver also calls wgt_.BeginPtr(wgt_idx)
    # before its compact byte-addressable read. Thus UOP wgt_idx must remain
    # within the dense WGT block depth, even for compact diagonal weights.
    if gi * TAPS > hw.wgt_blocks:
        raise ValueError("GEMM.DIAG: UOP weight index exceeds dense WGT depth; need of channel tiling.")
    if dw_blocks + gi > hw.wgt_blocks:
        raise ValueError("WGT SRAM: no space for DW and a single output group PW; need of channel tiling.")

    # A resident PW matrix occupies C_in*C_out bytes, i.e. gi*go
    # regular 16x16 WGT blocks. DW compact weights use dw_blocks
    # regular blocks when reserving their physical SRAM region.
    if pw_resident:
        pw_blocks = gi * go
        if dw_blocks + pw_blocks > hw.wgt_blocks:
            raise ValueError(
                f"PW resident requires {dw_blocks + pw_blocks} WGT blocks "
                f"({(dw_blocks + pw_blocks) * 256} B), "
                f"but only {hw.wgt_blocks} are available."
            )
        if go > MAX_ITER:
            raise ValueError("PW resident: output groups exceed GEMM loop limit.")
        chunk_size = go
    else:
        chunk_size = min(go, (hw.wgt_blocks - dw_blocks) // gi, MAX_ITER)
    chunks = tuple((first, min(chunk_size, go - first)) for first in range(0, go, chunk_size))
    uop_count = TAPS * gi + gi * len(chunks) + 2

    if uop_count > hw.uop_blocks:
        raise ValueError(f"UOP SRAM: requested {uop_count} UOP, available {hw.uop_blocks}; need channel decomposition.")

    # 3 rows of the fixed-width local input; both DW and PW tiles reside in ACC.
    candidates = (
        w,
        hw.inp_blocks // (3 * gi) - 2,
        hw.acc_blocks // (gi + go),
        MAX_ITER // max(gi, go),
        MAX_MEM_SIZE // max(gi, go),
        MAX_ITER,
    )
    t = min(candidates)
    if t < 1:
        raise ValueError("INP/ACC SRAM contain no pixel of the output; need channel tiling.")
    padded_w = (math.ceil(w / t) * t) + 2
    stride = padded_w * gi
    if stride > MAX_MEM_SIZE:
        raise ValueError(f"DRAM stride {stride} blocks > 65535: need of buffer for rows staging.")

    # DW UOPs and one set of PW UOPs for each weight-loading chunk.
    dw_uop = (0, TAPS * gi)
    k = dw_uop[1]
    pw_uops = []
    for _ in chunks:
        pw_uops.append((k, k + gi))
        k += gi
    dw_quant_uop, pw_quant_uop = (k, k + 1), (k + 1, k + 2)
    assert pw_quant_uop[1] == uop_count
    tiles = h * math.ceil(w / t)
    # Per tile: 15 fixed instructions + (LOAD WGT + GEMM) per PW chunk.
    # Resident PW: one additional layer-level LOAD, no per-tile PW LOADs.
    per_chunk = 1 if pw_resident else 2
    insns = (3 if pw_resident else 2) + tiles * (15 + per_chunk * len(chunks)) + 2
    if insns > MAX_INSN:
        raise ValueError(f"Program made of {insns} instructions > {MAX_INSN}; need subdivision of programs/batch.")
    return Plan(h, w, cin, cout, gi, go, t, padded_w, dw_blocks, chunk_size,
                chunks, t * gi, dw_uop, tuple(pw_uops), dw_quant_uop,
                pw_quant_uop, uop_count, tiles, insns, pw_resident)


def at(symbol: str, offset: int) -> str:
    return f"@{symbol}+{offset}@" if offset else f"@{symbol}@"


def quant_asm(label: str, uop: tuple[int, int], count: int, shift: int, zout: int,
              last_push: str | None = None) -> list[str]:
    ops = (("SHR", shift), ("ADD", zout), ("MAX", -128), ("MIN", 127))
    lines = []
    for i, (name, value) in enumerate(ops):
        lines += [f"FOR ({count}, 1) UOP ({label}_begin, {label}_end) FACTORS(1, 0, 0, 0)",
                  f"ALU.{name}(DST[{uop[0]}:{uop[1]}], {value})"]
        if i == 3 and last_push is not None:
            lines.append(f"PUSH({last_push})")
    return lines


def assemble(plan: Plan, dw_shift: int, pw_shift: int, zdw: int, zout: int) -> str:
    p = plan
    src_stride = (p.tile + 2) * p.gin
    lines = [
        f"# M19-Q: {p.h}x{p.w}x{p.cin} -> {p.cout}, tile={p.tile}, chunks={len(p.chunks)}",
        "# Signed INT8, symmetric weights, affine activations, scale=2^(-shift)",
        "dw_begin:",
    ]
    for g in range(p.gin):
        for dy in range(3):
            for dx in range(3):
                tap = dy * 3 + dx
                lines.append(f"{g}, {(dy*(p.tile+2)+dx)*p.gin+g}, {g*9+tap}")
    lines += ["dw_end:", ""]
    for chunk_id, (start, count) in enumerate(p.chunks):
        lines.append(f"pw{chunk_id}_begin:")
        for g in range(p.gin):
            lines.append(f"{p.pw_acc_base + start}, {g}, {p.dw_wgt_blocks + g}")
        lines += [f"pw{chunk_id}_end:", ""]
    lines += [
        "qdw_begin:", "0, 0, 0", "qdw_end:", "",
        "qpw_begin:", f"{p.pw_acc_base}, 0, 0", "qpw_end:", "",
        "barrier_begin:", "barrier_end:", "",
        f"LOAD(UOP[0], MEM[@UOP_ADDR@, {p.uop_count}])",
        f"LOAD(WGT[0], MEM[@DW_ADDR@, 1, {p.dw_wgt_blocks}, {p.dw_wgt_blocks}])",
        "",
    ]
    if p.pw_resident:
        # The entire PW matrix is packed by [output_group][input_group].
        # Keep it in WGT SRAM after the compact DW region, without reloading.
        pw_blocks = p.gin * p.gout
        lines += [
            f"LOAD(WGT[{p.dw_wgt_blocks}], MEM[@PW_ADDR@, 1, {pw_blocks}, {pw_blocks}])",
            "",
        ]
    tile_number = 0
    for y in range(p.h):
        for x in range(0, p.w, p.tile):
            width = min(p.tile, p.w - x)
            offset = (y * p.padded_w + x) * p.gin
            out_offset = (y * p.w + x) * p.gout
            lines += [f"# Output row {y}, columns {x}..{x + width - 1}"]
            if tile_number:
                lines.append("POP(EX->LD)")
            lines += [
                f"LOAD(INP[0], MEM[{at('INP_ADDR', offset)}, 3, {src_stride}, {p.padded_w * p.gin}])",
                "PUSH(LD->EX)",
                "",
                "POP(LD->EX, ST->EX)" if tile_number else "POP(LD->EX)",
                "FOR (1, 1) UOP (barrier_begin, barrier_end)",
                f"GEMM.RST(ACC[{p.uop_count}:{p.uop_count}])",
                f"LOAD(ACC[0], MEM[@BDW_ADDR@, 1, {width * p.gin}, {width * p.gin}])",
                f"LOAD(ACC[{p.pw_acc_base}], MEM[@BPW_ADDR@, 1, {width * p.gout}, {width * p.gout}])",
                "",
                f"FOR ({width}, 1) UOP (dw_begin, dw_end) FACTORS({p.gin}, 0, {p.gin}, 0, 0, 0)",
                f"GEMM.DIAG(ACC[{p.dw_uop[0]}:{p.dw_uop[1]}], INP[{p.dw_uop[0]}:{p.dw_uop[1]}], WGT[{p.dw_uop[0]}:{p.dw_uop[1]}])",
                *quant_asm("qdw", p.dw_quant_uop, width * p.gin, dw_shift, zdw),
                f"ACC_TO_INP(INP[0], ACC[0], {width * p.gin})",
            ]
            if p.pw_resident:
                lines.append("")
            else:
                # Wait until EX finishes reading the prior WGT chunk
                # before allowing LOAD to overwrite the shared WGT region.
                lines += ["PUSH(EX->LD)", ""]
            for chunk_id, (start, count) in enumerate(p.chunks):
                uop = p.pw_uops[chunk_id]
                if not p.pw_resident:
                    lines += [
                        "POP(EX->LD)",
                        f"LOAD(WGT[{p.dw_wgt_blocks}], MEM[{at('PW_ADDR', start * p.gin)}, 1, {count * p.gin}, {count * p.gin}])",
                        "PUSH(LD->EX)", "",
                        "POP(LD->EX)",
                    ]
                lines += [
                    f"FOR ({count}, {width}) UOP (pw{chunk_id}_begin, pw{chunk_id}_end) FACTORS(1, {p.gout}, 0, {p.gin}, {p.gin}, 0)",
                    f"GEMM(ACC[{uop[0]}:{uop[1]}], INP[{uop[0]}:{uop[1]}], WGT[{uop[0]}:{uop[1]}])",
                ]
                if not p.pw_resident and chunk_id + 1 < len(p.chunks):
                    lines += ["PUSH(EX->LD)", ""]
            last_push = "EX->ST, EX->LD" if tile_number + 1 < p.num_tiles else "EX->ST"
            lines += [
                *quant_asm("qpw", p.pw_quant_uop, width * p.gout, pw_shift, zout, last_push=last_push),
                "", "POP(EX->ST)",
                f"STOR(MEM[{at('OUT_ADDR', out_offset)}, 1, {width*p.gout}, {width*p.gout}], ACC[{p.pw_acc_base}])",
                "PUSH(ST->EX)", "",
            ]
            tile_number += 1
    assert tile_number == p.num_tiles
    lines += ["POP(ST->EX)", "FOR (1, 1) UOP (barrier_begin, barrier_end)",
              f"GEMM.RST(ACC[{p.uop_count}:{p.uop_count}])", "FINISH", ""]
    return "\n".join(lines)


def read_array(path: str, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    path = Path(path).expanduser().resolve()
    count = math.prod(shape)
    dt = np.dtype(dtype)
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
        if array.dtype != dt or array.shape != shape:
            raise ValueError(f"{path.name}: required shape={shape}, dtype={dt}; found shape={array.shape}, dtype={array.dtype}")
    elif path.suffix.lower() == ".bin":
        if path.stat().st_size != count * dt.itemsize:
            raise ValueError(f"{path.name}: expected {count*dt.itemsize} bytes, found {path.stat().st_size}")
        # Raw biases are explicitly little-endian.
        raw_type = np.dtype("<i4") if dt == np.dtype("int32") else dt
        array = np.fromfile(path, dtype=raw_type).reshape(shape)
    else:
        raise ValueError("Supported file extensions: .npy and .bin")
    return np.asarray(array, dtype=dt)


def make_inputs(args: argparse.Namespace) -> tuple[np.ndarray, ...]:
    paths = (args.image, args.dw, args.pw, args.dw_bias, args.pw_bias)
    if any(p is not None for p in paths):
        if not all(p is not None for p in paths):
            raise ValueError("Five input files or none (--seed)")
        return (
            read_array(args.image, (args.height, args.width, args.cin), np.int8),
            read_array(args.dw, (3, 3, args.cin), np.int8),
            read_array(args.pw, (args.cout, args.cin), np.int8),
            read_array(args.dw_bias, (args.cin,), np.int32),
            read_array(args.pw_bias, (args.cout,), np.int32),
        )
    rng = np.random.default_rng(args.seed)
    return (
        rng.integers(-80, 81, (args.height, args.width, args.cin), dtype=np.int8),
        rng.integers(-10, 11, (3, 3, args.cin), dtype=np.int8),
        rng.integers(-3, 4, (args.cout, args.cin), dtype=np.int8),
        rng.integers(-200, 201, (args.cin,), dtype=np.int32),
        rng.integers(-400, 401, (args.cout,), dtype=np.int32),
    )


def checked_bias(original: np.ndarray, weight_sum: np.ndarray,
                 center_z: int, rounding: int, max_abs_term: np.ndarray,
                 output_z: int, label: str) -> np.ndarray:
    original64 = original.astype(np.int64)
    corrected = original64 - center_z * weight_sum + rounding
    if np.any((corrected < -(1<<31)) | (corrected > (1<<31)-1)):
        raise ValueError(f"{label}: bias correction outside interval INT32")
    # Conservative guard against overflow of any intermediate signed accumulator.
    max_acc = np.abs(original64) + max_abs_term + rounding + abs(output_z)
    if np.any(max_acc > (1 << 31) - 1):
        raise ValueError(f"{label}: possible overflow INT32: choose smaller weights/bias")
    return corrected.astype("<i4")


def reference(image: np.ndarray, dw: np.ndarray, pw: np.ndarray,
              bd: np.ndarray, bp: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    h, w, cin = image.shape
    padded = np.pad(image.astype(np.int64), ((1,1),(1,1),(0,0)), constant_values=args.zx)
    acc_dw = np.broadcast_to(bd.astype(np.int64), (h,w,cin)).copy()
    for dy in range(3):
        for dx in range(3):
            acc_dw += (padded[dy:dy+h,dx:dx+w,:] - args.zx) * dw[dy,dx,:].astype(np.int64)
    dw_pre = ((acc_dw + (1 << (args.dw_shift-1))) >> args.dw_shift) + args.zdw
    dw_int8 = np.clip(dw_pre, -128, 127).astype(np.int8)
    center = (dw_int8.astype(np.int64).reshape(h*w,cin) - args.zdw)
    # Chunk the reference to limit temporary matrix memory on large images.
    pw64 = pw.astype(np.int64)
    out = np.empty((h*w,pw.shape[0]), np.int8)
    below_pw = above_pw = 0
    for start in range(0,h*w,128):
        end = min(start + 128,h*w)
        acc_pw = center[start:end] @ pw64.T + bp.astype(np.int64)
        pw_pre = ((acc_pw + (1 << (args.pw_shift-1))) >> args.pw_shift) + args.zout
        below_pw += int(np.count_nonzero(pw_pre < -128))
        above_pw += int(np.count_nonzero(pw_pre > 127))
        out[start:end] = np.clip(pw_pre,-128,127).astype(np.int8)
    stats = {
        "dw_saturation_low": int(np.count_nonzero(dw_pre < -128)),
        "dw_saturation_high": int(np.count_nonzero(dw_pre > 127)),
        "pw_saturation_low": below_pw,
        "pw_saturation_high": above_pw,
    }
    return out.reshape(h,w,pw.shape[0]), stats


def prepare_buffers(plan: Plan, arrays: tuple[np.ndarray,...], args: argparse.Namespace,
                    data_dir: Path) -> dict:
    image, dw, pw, bd, bp = arrays
    p = plan
    # Extra right-column padding ensures identical local SRAM row pitch even for
    # the last, shorter tile. Its values encode physical zero as input ZP.
    padded = np.full((p.h+2,p.padded_w,p.cin), args.zx, dtype=np.int8)
    padded[1:1+p.h,1:1+p.w,:] = image
    dw_blk = np.ascontiguousarray(dw.reshape(9,p.gin,16).transpose(1,0,2))
    dw_blob = dw_blk.tobytes() + bytes(p.dw_wgt_blocks*256-dw_blk.nbytes)
    pw_blk = np.ascontiguousarray(pw.reshape(p.gout,16,p.gin,16).transpose(0,2,1,3))
    sumdw = dw.astype(np.int64).sum(axis=(0,1))
    sumpw = pw.astype(np.int64).sum(axis=1)
    maxdw = max(abs(-128-args.zx),abs(127-args.zx)) * np.abs(dw.astype(np.int64)).sum(axis=(0,1))
    maxpw = max(abs(-128-args.zdw),abs(127-args.zdw)) * np.abs(pw.astype(np.int64)).sum(axis=1)
    bd_corr = checked_bias(bd,sumdw,args.zx,1<<(args.dw_shift-1),maxdw,args.zdw,"DW")
    bp_corr = checked_bias(bp,sumpw,args.zdw,1<<(args.pw_shift-1),maxpw,args.zout,"PW")
    bias_dw = np.tile(bd_corr, p.tile).astype("<i4")
    bias_pw = np.tile(bp_corr, p.tile).astype("<i4")
    # Corrected biases are represented as VTA ACC elements (16 signed i32 = 64B).
    assert bias_dw.nbytes == p.tile*p.gin*64 and bias_pw.nbytes == p.tile*p.gout*64
    exp, sat = reference(image,dw,pw,bd,bp,args)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir/"padded_input.bin").write_bytes(padded.tobytes())
    (data_dir/"dw_weights.bin").write_bytes(dw_blob)
    (data_dir/"pw_weights.bin").write_bytes(pw_blk.tobytes())
    (data_dir/"bias_dw.bin").write_bytes(bias_dw.tobytes())
    (data_dir/"bias_pw.bin").write_bytes(bias_pw.tobytes())
    (data_dir/"expected.bin").write_bytes(exp.tobytes())
    return sat


def build_config(plan: Plan) -> dict:
    return {
        "max_instructions": min(MAX_INSN, plan.instruction_count + 32),
        "max_uops": plan.uop_count,
        "buffers": {
            "INP_ADDR": {"memory": "INP", "file": "padded_input.bin"},
            "DW_ADDR": {"memory": "WGT", "file": "dw_weights.bin"},
            "PW_ADDR": {"memory": "WGT", "file": "pw_weights.bin"},
            "BDW_ADDR": {"memory": "ACC", "file": "bias_dw.bin"},
            "BPW_ADDR": {"memory": "ACC", "file": "bias_pw.bin"},
            "OUT_ADDR": {"memory": "OUT", "size": plan.h * plan.w * plan.cout,
                         "expect": "expected.bin", "save": "output.bin", "dtype": "int8"},
        },
    }


def find_root(given: str | None) -> Path:
    roots = [Path(given).resolve()] if given else [Path.cwd(), *Path(__file__).resolve().parents]
    for root in roots:
        if (root/"run.sh").is_file() and (root/"src/assembler.c").is_file():
            return root
    raise ValueError("Repository VTA not found: execute from its root or give --root /workspace/vta-project")


def main() -> None:
    ap = argparse.ArgumentParser(description="M19-Q VTA: tile generator for DW 3x3 + PW 1x1 with INT8 requantization")
    ap.add_argument("--height",type=int,required=True)
    ap.add_argument("--width",type=int,required=True)
    ap.add_argument("--cin",type=int,required=True)
    ap.add_argument("--cout",type=int,required=True)
    ap.add_argument("--image",help=".npy/.bin INT8 [height,width,cin]")
    ap.add_argument("--dw",help=".npy/.bin INT8 [3,3,cin]")
    ap.add_argument("--pw",help=".npy/.bin INT8 [cout,cin]")
    ap.add_argument("--dw-bias",help=".npy/.bin INT32 [cin]")
    ap.add_argument("--pw-bias",help=".npy/.bin INT32 [cout]")
    ap.add_argument("--seed",type=int,default=2026,help="Generate test input if nothing is passed")
    ap.add_argument("--zx",type=int,default=7)
    ap.add_argument("--zdw",type=int,default=-5)
    ap.add_argument("--zout",type=int,default=11)
    ap.add_argument("--dw-shift",type=int,default=3)
    ap.add_argument("--pw-shift",type=int,default=5)
    ap.add_argument("--pw-resident", action="store_true",
                    help="Load all pointwise weights once into WGT SRAM, if they fit")
    ap.add_argument("--case",default="M19Q_shape_test")
    ap.add_argument("--root",help="VTA repository root")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",args.case):
        ap.error("--case: characters, numbers, hyphens, and underscores only")
    for n in ("zx","zdw","zout"):
        if not -128 <= getattr(args,n) <= 127:
            ap.error(n+" must belong to [-128, 127]")
    for n in ("dw_shift","pw_shift"):
        if not 1 <= getattr(args,n) <= 15:
            ap.error(n+" must belong to [1, 15]")
    try:
        root = find_root(args.root)
        hw = Hardware.from_repo(root)
        plan = make_plan(args.height,args.width,args.cin,args.cout,hw,
                         pw_resident=args.pw_resident)
        arrays = make_inputs(args)
        data_dir = root/"experiments/quantization"/args.case
        asm_path = root/"experimental/assembly/quantization"/(args.case+".asm")
        sat = prepare_buffers(plan,arrays,args,data_dir)
        asm = assemble(plan,args.dw_shift,args.pw_shift,args.zdw,args.zout)
        asm_path.parent.mkdir(parents=True,exist_ok=True)
        asm_path.write_text(compact_assembly(asm),encoding="utf-8")
        config = build_config(plan)
        (data_dir/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
        # Check expected mnemonic counts. Note: 1 FOR+GEMM per PW chunk.
        assert asm.count("STOR(") == plan.num_tiles
        assert asm.count("GEMM.DIAG(") == plan.num_tiles
        assert asm.count("ACC_TO_INP(") == plan.num_tiles
        assert asm.count("ALU.MIN(") == 2*plan.num_tiles
        assert asm.count("GEMM(ACC[") == plan.num_tiles*len(plan.chunks)
        expected_pw_loads = 1 if plan.pw_resident else plan.num_tiles*len(plan.chunks)
        assert asm.count(f"LOAD(WGT[{plan.dw_wgt_blocks}]") == expected_pw_loads
        print("Assembly:",asm_path.relative_to(root))
        print("Data:",data_dir.relative_to(root))
        print(f"Shape: {args.height}x{args.width}x{args.cin} -> {args.cout}")
        print(f"Hardware: INP={hw.inp_bytes}B WGT={hw.wgt_bytes}B ACC={hw.acc_bytes}B UOP={hw.uop_blocks}")
        print(f"Tile width: {plan.tile}; spatial tiles: {plan.num_tiles}; PW chunks: {len(plan.chunks)}")
        print(f"Instructions: {plan.instruction_count}, UOPs: {plan.uop_count}")
        pw_load_bytes = args.cin * args.cout * (1 if plan.pw_resident else plan.num_tiles)
        print(f"PW schedule: {'resident' if plan.pw_resident else 'reload per tile'}")
        print(f"PW LOAD count: {expected_pw_loads}; PW payload: {pw_load_bytes} B")
        print("Expected DW MAC:",args.height*args.width*args.cin*9)
        print("Expected PW MAC:",args.height*args.width*args.cin*args.cout)
        print("Expected output bytes:",args.height*args.width*args.cout)
        print("Saturation counts:",sat)
        print("Run:")
        print(f"./run.sh {asm_path.relative_to(root)} {data_dir.relative_to(root)}/config.json --dry-run")
        print(f"./run.sh {asm_path.relative_to(root)} {data_dir.relative_to(root)}/config.json")
    except (ValueError, KeyError, subprocess.CalledProcessError) as e:
        ap.error(str(e))


if __name__ == "__main__":
    main()
