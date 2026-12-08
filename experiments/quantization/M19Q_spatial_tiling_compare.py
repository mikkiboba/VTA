#!/usr/bin/env python3
"""Experimental 2-D output-stationary DW(3x3)+PW(1x1) for extended VTA.

This is Step 4, kept separate from the verified M19Q/channel-block generators.
Input/output spatial sizes must be exact multiples of tile_h/tile_w.  The 3x3
convolution uses stride 1 and same padding. Cb=16 and Ko=K (all PW outputs
for one spatial tile are accumulated in ACC across all input-channel blocks).

The functional simulator (not this Python file) must validate generated assembly.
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
INP_BYTES = 16              # 16 signed INT8 lanes
WGT_BYTES = 256             # 16 x 16 signed INT8 lanes
ACC_BYTES = 64              # 16 signed INT32 lanes
MAX_INSNS = 65536
MAX_U16 = (1 << 16) - 1
MAX_ITER = (1 << 14) - 1


@dataclass(frozen=True)
class Plan:
    height: int
    width: int
    tile_h: int
    tile_w: int
    cin: int
    cout: int
    gi: int
    go: int
    dw_blocks: int
    pw_mode: str
    pw_base: int
    qdw_idx: int
    qpw_idx: int
    num_uops: int
    wgt_capacity: int

    @property
    def pixels(self) -> int:
        return self.tile_h * self.tile_w

    @property
    def num_tiles(self) -> int:
        return (self.height // self.tile_h) * (self.width // self.tile_w)

    @property
    def pw_load_count(self) -> int:
        return 1 if self.pw_mode == "resident" else self.gi * self.num_tiles

    @property
    def pw_load_bytes(self) -> int:
        return self.cin * self.cout if self.pw_mode == "resident" else self.num_tiles * self.cin * self.cout

    @property
    def dw_mac(self) -> int:
        return 9 * self.height * self.width * self.cin

    @property
    def pw_mac(self) -> int:
        return self.height * self.width * self.cin * self.cout


def make_plan(height: int, width: int, tile_h: int, tile_w: int,
              cin: int, cout: int, pw_mode: str = "auto",
              inp_kib: int = 32, wgt_kib: int = 256,
              acc_kib: int = 128, uop_depth: int = 8192) -> Plan:
    if min(height, width, tile_h, tile_w) < 1:
        raise ValueError("height, width and spatial tile dimensions must be positive")
    if tile_h > height or tile_w > width or height % tile_h or width % tile_w:
        raise ValueError("first experiment requires tile_h | height and tile_w | width")
    if cin < B or cout < B or cin % B or cout % B:
        raise ValueError("cin/cout must be positive multiples of 16")
    if pw_mode not in ("auto", "resident", "stream"):
        raise ValueError("pw_mode must be auto, resident or stream")
    if min(inp_kib, wgt_kib, acc_kib, uop_depth) < 1:
        raise ValueError("memory capacities must be positive")

    gi, go = cin // B, cout // B
    npix = tile_h * tile_w
    dw_blocks = math.ceil(9 * cin / WGT_BYTES)
    wgt_capacity = wgt_kib * 1024 // WGT_BYTES
    resident_fits = dw_blocks + gi * go <= wgt_capacity
    mode = ("resident" if resident_fits else "stream") if pw_mode == "auto" else pw_mode
    if mode == "resident" and not resident_fits:
        raise ValueError("DW + entire PW matrix do not fit in WGT SRAM")
    if dw_blocks + (gi * go if mode == "resident" else go) > wgt_capacity:
        raise ValueError("DW + current PW slice exceed WGT SRAM")
    # RunGEMM() calls wgt_.BeginPtr(wgt_idx) even for compact GEMM.DIAG.
    if 9 * gi > wgt_capacity:
        raise ValueError("GEMM.DIAG weight UOP indices exceed dense WGT depth")
    if (tile_h + 2) * (tile_w + 2) * INP_BYTES > inp_kib * 1024:
        raise ValueError("input tile plus halo exceed INP SRAM")
    pw_base = npix
    if (npix + npix * go) * ACC_BYTES > acc_kib * 1024:
        raise ValueError("DW + persistent PW accumulators exceed ACC SRAM")
    pw_uops = gi * go if mode == "resident" else go
    qdw_idx = 9 * gi + pw_uops
    qpw_idx = qdw_idx + 1
    num_uops = qpw_idx + 1
    if num_uops > uop_depth:
        raise ValueError("UOP SRAM capacity exceeded")
    if max(tile_h, tile_w, npix, go) > MAX_ITER:
        raise ValueError("VTA loop iteration field exceeded")
    # Strides and load/store extents are encoded as 16-bit values.
    if max(tile_h + 2, tile_w + 2, width + 2, npix, npix*go,
           width*go, tile_w*go) > MAX_U16:
        raise ValueError("a 16-bit LOAD/STORE dimension or stride is exceeded")
    # GEMM FACTORS are narrower than LOAD stride fields: each factor width
    # is log2(the corresponding SRAM depth), as defined in hw_spec.h.
    inp_depth = inp_kib * 1024 // INP_BYTES
    acc_depth = acc_kib * 1024 // ACC_BYTES
    if tile_w * go >= acc_depth or tile_w >= acc_depth:
        raise ValueError("GEMM destination factors exceed ACC index field")
    if tile_w + 2 >= inp_depth or tile_w >= inp_depth:
        raise ValueError("GEMM source factors exceed INP index field")
    return Plan(height, width, tile_h, tile_w, cin, cout, gi, go,
                dw_blocks, mode, pw_base, qdw_idx, qpw_idx,
                num_uops, wgt_capacity)


def symbol(name: str, offset: int = 0) -> str:
    return f"@{name}+{offset}@" if offset else f"@{name}@"


def quant_asm(label: str, uop: int, entries: int,
              shift: int, zero_point: int) -> list[str]:
    lines: list[str] = []
    for op, value in (("SHR", shift), ("ADD", zero_point),
                      ("MAX", -128), ("MIN", 127)):
        lines.extend([
            f"FOR ({entries}, 1) UOP ({label}_begin, {label}_end) FACTORS(1, 0, 0, 0)",
            f"ALU.{op}(DST[{uop}:{uop+1}], {value})",
        ])
    return lines


def assembly(p: Plan, dw_shift: int, pw_shift: int,
             zdw: int, zout: int) -> str:
    th, tw, gi, go = p.tile_h, p.tile_w, p.gi, p.go
    npix, wp, hp = p.pixels, p.width+2, p.height+2
    lines = [
        f"# Step 4: {p.height}x{p.width}x{p.cin} -> {p.cout}; tile={th}x{tw}, Cb=16",
        f"# PW mode={p.pw_mode}; ACC_DW=[0:{npix}), ACC_PW=[{npix}:{npix+npix*go})",
        "# 3x3 depthwise with global padded NCHW16 input, no im2col",
    ]

    # DW: 9 compact weights per 16-channel group. Each GEMM.DIAG UOP
    # selects a kernel tap. 2-D FOR handles the spatial destination layout.
    for g in range(gi):
        lines.append(f"dw{g}_begin:")
        for dy in range(3):
            for dx in range(3):
                lines.append(f"0, {dy*(tw+2)+dx}, {g*9+3*dy+dx}")
        lines.extend([f"dw{g}_end:", ""])

    # PW GEMM: each UOP selects one output group and the current Cb=16.
    if p.pw_mode == "resident":
        for g in range(gi):
            lines.append(f"pw{g}_begin:")
            for k in range(go):
                lines.append(f"{npix+k}, 0, {p.dw_blocks+k*gi+g}")
            lines.extend([f"pw{g}_end:", ""])
    else:
        lines.append("pw_begin:")
        for k in range(go):
            lines.append(f"{npix+k}, 0, {p.dw_blocks+k}")
        lines.extend(["pw_end:", ""])

    lines.extend([
        "qdw_begin:", "0, 0, 0", "qdw_end:",
        "qpw_begin:", f"{npix}, 0, 0", "qpw_end:",
        "barrier_begin:", "barrier_end:", "",
        f"LOAD(UOP[0], MEM[{symbol('UOP_ADDR')}, {p.num_uops}])",
        f"LOAD(WGT[0], MEM[{symbol('DW_ADDR')}, 1, {p.dw_blocks}, {p.dw_blocks}])",
    ])
    if p.pw_mode == "resident":
        lines.append(
            f"LOAD(WGT[{p.dw_blocks}], MEM[{symbol('PW_ADDR')}, 1, {gi*go}, {gi*go}])"
        )
    lines.append("")

    n_tiles = p.num_tiles
    tile_idx = 0
    for y0 in range(0, p.height, th):
        for x0 in range(0, p.width, tw):
            lines.extend([
                f"# Tile {tile_idx+1}/{n_tiles}: output rows {y0}..{y0+th-1}, "
                f"cols {x0}..{x0+tw-1}",
            ])
            if tile_idx:
                # Wait for the previous STORE before overwriting ACC_PW.
                # The assembler does NOT accept POP(ST->EX) on LOAD(ACC),
                # even though this LOAD executes in the Compute queue.
                # Attach the dependency to an empty GEMM.RST instead:
                # it consumes the token without touching any accumulator.
                lines.extend([
                    "POP(ST->EX)",
                    "FOR (1, 1) UOP (barrier_begin, barrier_end)",
                    f"GEMM.RST(ACC[{p.num_uops}:{p.num_uops}])",
                ])
            lines.extend([
                f"LOAD(ACC[{npix}], MEM[{symbol('BPW_ADDR')}, 1, {npix*go}, {npix*go}])",
                "",
            ])

            for g in range(gi):
                lines.append(f"# c_block={g} (channels {g*B}..{(g+1)*B-1})")
                if tile_idx or g:
                    # Wait for the previous PW GEMM before overwriting INP/WGT.
                    lines.append("POP(EX->LD)")
                inp_offset = g * hp * wp + y0 * wp + x0
                lines.extend([
                    f"LOAD(INP[0], MEM[{symbol('INP_ADDR', inp_offset)}, "
                    f"{th+2}, {tw+2}, {wp}])",
                    "PUSH(LD->EX)",
                ])
                if p.pw_mode == "stream":
                    lines.extend([
                        f"LOAD(WGT[{p.dw_blocks}], MEM[{symbol('PW_ADDR', g*go)}, 1, {go}, {go}])",
                        "PUSH(LD->EX)",
                    ])
                lines.extend([
                    # LOAD(ACC) belongs to Compute queue in VTA sim_tlpp.cc.
                    f"LOAD(ACC[0], MEM[{symbol('BDW_ADDR', g*npix)}, 1, {npix}, {npix}])",
                    "POP(LD->EX)",
                    # Loop OUT=rows, IN=cols, UOP=taps.
                    # FACTORS(dst_row,dst_col,inp_row,inp_col,wgt_row,wgt_col)
                    f"FOR ({th}, {tw}) UOP (dw{g}_begin, dw{g}_end) "
                    f"FACTORS({tw}, 1, {tw+2}, 1, 0, 0)",
                    f"GEMM.DIAG(ACC[{9*g}:{9*(g+1)}], INP[{9*g}:{9*(g+1)}], "
                    f"WGT[{9*g}:{9*(g+1)}])",
                ])
                lines.extend(quant_asm("qdw", p.qdw_idx, npix, dw_shift, zdw))
                lines.append(f"ACC_TO_INP(INP[0], ACC[0], {npix})")
                if p.pw_mode == "stream":
                    lines.append("POP(LD->EX)")
                pw_range = (f"pw{g}_begin, pw{g}_end" if p.pw_mode == "resident"
                            else "pw_begin, pw_end")
                pw_lo = 9*gi + (g*go if p.pw_mode == "resident" else 0)
                lines.extend([
                    # Each output location has go accumulator entries.
                    # INP has one entry per output location, generated by A2I.
                    f"FOR ({th}, {tw}) UOP ({pw_range}) "
                    f"FACTORS({tw*go}, {go}, {tw}, 1, 0, 0)",
                    f"GEMM(ACC[{pw_lo}:{pw_lo+go}], INP[{pw_lo}:{pw_lo+go}], "
                    f"WGT[{pw_lo}:{pw_lo+go}])",
                ])
                if g < gi-1 or tile_idx < n_tiles-1:
                    # The next LOAD may reuse INP and streamed WGT.
                    lines.append("PUSH(EX->LD)")
                lines.append("")

            lines.extend(["# C reduction complete: PW requantization and output STORE"])
            lines.extend(quant_asm("qpw", p.qpw_idx, npix*go, pw_shift, zout))
            lines.extend([
                "PUSH(EX->ST)",
                "POP(EX->ST)",
                # TruncStore implements 2-D rows with x_stride in DRAM.
                f"STOR(MEM[{symbol('OUT_ADDR', (y0*p.width+x0)*go)}, "
                f"{th}, {tw*go}, {p.width*go}], ACC[{npix}])",
                "PUSH(ST->EX)", "",
            ])
            tile_idx += 1

    lines.extend([
        # Consume final STORE completion before FINISH.
        "POP(ST->EX)",
        "FOR (1, 1) UOP (barrier_begin, barrier_end)",
        f"GEMM.RST(ACC[{p.num_uops}:{p.num_uops}])",
        "FINISH", "",
    ])
    return "\n".join(lines)


def tensors(p: Plan, seed: int, zx: int, zdw: int, zout: int,
            dw_shift: int, pw_shift: int,
            arrays: tuple[np.ndarray, ...] | None = None
            ) -> tuple[dict[str, bytes], np.ndarray]:
    H, W, C, K, gi, go = p.height, p.width, p.cin, p.cout, p.gi, p.go
    npix = p.pixels
    if arrays is None:
        rng = np.random.default_rng(seed)
        x = rng.integers(-80, 81, (H,W,C), dtype=np.int8)
        wd = rng.integers(-10, 11, (3,3,C), dtype=np.int8)
        wp = rng.integers(-3, 4, (K,C), dtype=np.int8)
        bd = rng.integers(-200, 201, C, dtype=np.int32)
        bp = rng.integers(-400, 401, K, dtype=np.int32)
    else:
        # Explicitly share the exact same numerical tensors with M19Q.
        if len(arrays) != 5:
            raise ValueError("arrays must contain (input, DW weights, PW weights, DW bias, PW bias)")
        x, wd, wp, bd, bp = arrays
        expected_shapes = ((H,W,C), (3,3,C), (K,C), (C,), (K,))
        expected_types = (np.int8, np.int8, np.int8, np.int32, np.int32)
        for label, item, shape, dtype in zip(
            ("input", "DW weights", "PW weights", "DW bias", "PW bias"),
            arrays, expected_shapes, expected_types
        ):
            if item.shape != shape or item.dtype != np.dtype(dtype):
                raise ValueError(f"{label}: expected {shape} {np.dtype(dtype)}, got {item.shape} {item.dtype}")

    # Independent mathematical CPU reference, affine activation zero-points.
    xp = np.pad(x.astype(np.int64), ((1,1),(1,1),(0,0)), constant_values=zx)
    dw_acc = np.broadcast_to(bd.astype(np.int64), (H,W,C)).copy()
    for dy in range(3):
        for dx in range(3):
            dw_acc += (xp[dy:dy+H,dx:dx+W] - zx) * wd[dy,dx].astype(np.int64)
    dw_q = np.clip(((dw_acc + (1 << (dw_shift-1))) >> dw_shift) + zdw,
                   -128, 127).astype(np.int8)
    # Flatten positions for fast matrix multiply, keep full K output channels.
    pw_acc = (dw_q.reshape(H*W,C).astype(np.int64) - zdw) @ wp.astype(np.int64).T
    pw_acc += bp.astype(np.int64)
    expected = np.clip(((pw_acc + (1 << (pw_shift-1))) >> pw_shift) + zout,
                       -128, 127).astype(np.int8).reshape(H,W,K)

    # [channel block, globally padded row, globally padded col, 16].
    packed_x = np.ascontiguousarray(
        xp.astype(np.int8).reshape(H+2,W+2,gi,B).transpose(2,0,1,3))
    dw_packed = np.ascontiguousarray(wd.reshape(9,gi,B).transpose(1,0,2))
    dw_blob = dw_packed.tobytes()
    dw_blob += bytes(p.dw_blocks*WGT_BYTES - len(dw_blob))
    pw4 = wp.reshape(go,B,gi,B)
    if p.pw_mode == "resident":
        pw_packed = np.ascontiguousarray(pw4.transpose(0,2,1,3))
    else:
        pw_packed = np.ascontiguousarray(pw4.transpose(2,0,1,3))

    bd_corr = bd.astype(np.int64) - zx * wd.astype(np.int64).sum((0,1))
    bd_corr += 1 << (dw_shift-1)
    bp_corr = bp.astype(np.int64) - zdw * wp.astype(np.int64).sum(1)
    bp_corr += 1 << (pw_shift-1)
    for label, bias in (("DW",bd_corr),("PW",bp_corr)):
        if np.any((bias < -(1<<31)) | (bias > (1<<31)-1)):
            raise ValueError(f"corrected {label} bias out of INT32 range")
    bd_buffer = np.broadcast_to(bd_corr.reshape(gi,1,B), (gi,npix,B)).astype("<i4")
    bp_buffer = np.broadcast_to(bp_corr, (npix,K)).astype("<i4")
    buffers = {
        "padded_input.bin": packed_x.tobytes(),
        "dw_weights.bin": dw_blob,
        "pw_weights.bin": pw_packed.tobytes(),
        "bias_dw.bin": bd_buffer.tobytes(),
        "bias_pw.bin": bp_buffer.tobytes(),
        "expected.bin": expected.tobytes(),
    }
    return buffers, expected


def simulate_packed(p: Plan, buffers: dict[str, bytes],
                    dw_shift: int, pw_shift: int, zdw: int, zout: int) -> np.ndarray:
    """Independent array-level simulation of the tiled memory organization."""
    H, W, gi, go, th, tw = (p.height,p.width,p.gi,p.go,p.tile_h,p.tile_w)
    npix = p.pixels
    x = np.frombuffer(buffers["padded_input.bin"], np.int8).reshape(gi,H+2,W+2,B)
    wd = np.frombuffer(buffers["dw_weights.bin"], np.int8)[:gi*9*B].reshape(gi,9,B)
    if p.pw_mode == "resident":
        wp = np.frombuffer(buffers["pw_weights.bin"], np.int8).reshape(go,gi,B,B)
    else:
        wp = np.frombuffer(buffers["pw_weights.bin"], np.int8).reshape(gi,go,B,B)
    bd = np.frombuffer(buffers["bias_dw.bin"], "<i4").reshape(gi,npix,B)
    bp = np.frombuffer(buffers["bias_pw.bin"], "<i4").reshape(npix,go,B)
    out = np.empty((H,W,p.cout),np.int8)
    for y0 in range(0,H,th):
        for x0 in range(0,W,tw):
            acc_pw = bp.astype(np.int64).copy()
            for g in range(gi):
                # Extract the current DMA input rectangle, including its halo.
                patch = x[g,y0:y0+th+2,x0:x0+tw+2]
                acc_dw = bd[g].astype(np.int64).copy().reshape(th,tw,B)
                for dy in range(3):
                    for dx in range(3):
                        acc_dw += (patch[dy:dy+th,dx:dx+tw].astype(np.int64) *
                                   wd[g,3*dy+dx].astype(np.int64))
                dw_q = np.clip((acc_dw >> dw_shift) + zdw, -128, 127).astype(np.int8)
                pw_w = wp[:,g] if p.pw_mode == "resident" else wp[g]
                acc_pw += np.einsum("pi,koi->pko", dw_q.reshape(npix,B).astype(np.int64),
                                     pw_w.astype(np.int64))
            result = np.clip((acc_pw.reshape(npix,p.cout) >> pw_shift) + zout,
                             -128, 127).astype(np.int8).reshape(th,tw,p.cout)
            out[y0:y0+th,x0:x0+tw] = result
    return out


def instruction_count(code: str) -> int:
    # Pseudo directives, UOP labels and dependencies do not emit instructions.
    return len(re.findall(r"^(?:LOAD\(|GEMM\.DIAG\(|GEMM\(|GEMM\.RST\(|ALU\.|ACC_TO_INP\(|STOR\(|FINISH$)",
                          code, flags=re.MULTILINE))


def build_config(p: Plan, code: str) -> dict:
    count = instruction_count(code)
    if count > MAX_INSNS:
        raise ValueError("instruction count exceeds VTA runner limit")
    return {
        "max_instructions": min(MAX_INSNS, max(256,count+32)),
        "max_uops": p.num_uops,
        "buffers": {
            "INP_ADDR": {"memory": "INP", "file": "padded_input.bin"},
            "DW_ADDR": {"memory": "WGT", "file": "dw_weights.bin"},
            "PW_ADDR": {"memory": "WGT", "file": "pw_weights.bin"},
            "BDW_ADDR": {"memory": "ACC", "file": "bias_dw.bin"},
            "BPW_ADDR": {"memory": "ACC", "file": "bias_pw.bin"},
            "OUT_ADDR": {"memory": "OUT", "size": p.height*p.width*p.cout,
                         "expect": "expected.bin", "save": "output.bin", "dtype": "int8"},
        },
    }


def generate(root: Path, case: str, height: int, width: int,
             tile_h: int, tile_w: int, cin: int, cout: int,
             seed: int, zx: int, zdw: int, zout: int,
             dw_shift: int, pw_shift: int, pw_mode: str,
             inp_kib: int = 32, wgt_kib: int = 256,
             acc_kib: int = 128, uop_depth: int = 8192,
             arrays: tuple[np.ndarray, ...] | None = None) -> tuple[Plan, Path, Path]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case):
        raise ValueError("case may only contain alphanumerics, '-' and '_'")
    if any(not(-128 <= z <= 127) for z in (zx,zdw,zout)):
        raise ValueError("zero-points must fit signed INT8")
    if any(not(1 <= s <= 15) for s in (dw_shift,pw_shift)):
        raise ValueError("shift amounts must be in [1,15]")
    p = make_plan(height,width,tile_h,tile_w,cin,cout,pw_mode,
                  inp_kib,wgt_kib,acc_kib,uop_depth)
    buffers, expected = tensors(p,seed,zx,zdw,zout,dw_shift,pw_shift,arrays=arrays)
    actual = simulate_packed(p,buffers,dw_shift,pw_shift,zdw,zout)
    if not np.array_equal(expected,actual):
        raise AssertionError("packed tile execution differs from independent CPU reference")
    code = assembly(p,dw_shift,pw_shift,zdw,zout)
    if code.count("GEMM.DIAG(") != p.gi*p.num_tiles:
        raise AssertionError("unexpected DW instruction count")
    if code.count("ACC_TO_INP(") != p.gi*p.num_tiles:
        raise AssertionError("unexpected ACC_TO_INP instruction count")
    if code.count("GEMM(ACC[") != p.gi*p.num_tiles:
        raise AssertionError("unexpected PW GEMM instruction count")
    if code.count("STOR(") != p.num_tiles:
        raise AssertionError("unexpected STORE count")
    if code.count(f"LOAD(WGT[{p.dw_blocks}]") != p.pw_load_count:
        raise AssertionError("unexpected PW WGT LOAD count")
    config = build_config(p,code)
    data_dir = root / "experiments/quantization" / case
    asm_path = root / "experimental/assembly/quantization" / f"{case}.asm"
    data_dir.mkdir(parents=True,exist_ok=True)
    asm_path.parent.mkdir(parents=True,exist_ok=True)
    for name,payload in buffers.items():
        (data_dir/name).write_bytes(payload)
    asm_path.write_text(compact_assembly(code),encoding="utf-8")
    (data_dir/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    print(f"Shape: {height}x{width}x{cin} -> {cout}; tile={tile_h}x{tile_w}; tiles={p.num_tiles}")
    print(f"ACC_DW=[0:{p.pixels}), ACC_PW=[{p.pixels}:{p.pixels*(1+p.go)})")
    print(f"PW mode: {p.pw_mode}; WGT DW blocks={p.dw_blocks}; PW LOAD count={p.pw_load_count}")
    print(f"PW traffic={p.pw_load_bytes} B; DW traffic={p.dw_blocks*WGT_BYTES} B")
    print(f"Instructions={instruction_count(code)}; UOPs={p.num_uops}")
    print(f"Expected DW MACs={p.dw_mac}; PW MACs={p.pw_mac}")
    print(f"Output bytes={expected.nbytes}; CPU / packed: PASS")
    print(f"CPU first 16 output values: {expected.reshape(-1)[:16].tolist()}")
    print(f"Assembly: {asm_path.relative_to(root)}")
    print(f"Config: {(data_dir/'config.json').relative_to(root)}")
    print("Run:")
    print(f"./run.sh {asm_path.relative_to(root)} {data_dir.relative_to(root)}/config.json --dry-run")
    print(f"./run.sh {asm_path.relative_to(root)} {data_dir.relative_to(root)}/config.json")
    return p,asm_path,data_dir


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.cwd())
    ap.add_argument("--case",default="Q_os_2d_small")
    ap.add_argument("--height",type=int,default=2)
    ap.add_argument("--width",type=int,default=4)
    ap.add_argument("--tile-h",type=int,default=2)
    ap.add_argument("--tile-w",type=int,default=2)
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
    a=ap.parse_args()
    try:
        generate(a.root.resolve(),a.case,a.height,a.width,a.tile_h,a.tile_w,
                 a.cin,a.cout,a.seed,a.zx,a.zdw,a.zout,a.dw_shift,a.pw_shift,
                 a.pw_mode,a.inp_kib,a.wgt_kib,a.acc_kib,a.uop_depth)
    except (ValueError, AssertionError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
