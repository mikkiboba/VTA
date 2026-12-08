#!/usr/bin/env python3
"""Step 9: coalesce PW transfers for several consecutive Cb=16 input blocks.

This is a non-destructive derivative of the verified Step-7 bias-broadcast
program.  --cb=32 means one PW DMA for 2 input groups (not one DW GEMM with
32 input channels).  The working 16-lane DW/PW arithmetic, packed tensors,
quantization, ACC layout, and FIFO barriers are preserved.

Requires the verified Step-5 M19Q_spatial_tiling_compare.py and the fixed
Step-7 M19Q_bias_broadcast_demo.py in the same folder.

The functional VTA C++ simulator must validate the emitted assembly.
"""

from __future__ import annotations
from asm_syntax import compact_assembly

import argparse
import json
import re
from pathlib import Path

import numpy as np
import M19Q_spatial_tiling_compare as base
import M19Q_bias_broadcast_demo as bias

MAX_LABELS = 128  # the current src/assembler.c, not the ISA


def validate_group(p: base.Plan, cb: int, wgt_kib: int = 256,
                   uop_depth: int = 8192) -> tuple[int, int, int]:
    """Return (blocks per PW transfer, total UOP count, PW DMAs per layer)."""
    if cb < 16 or cb % 16:
        raise ValueError("--cb must be a positive multiple of 16")
    n = cb // 16
    if n > p.gi:
        raise ValueError("--cb cannot exceed cin in this experiment")
    if n > 1 and p.pw_mode != "stream":
        raise ValueError("grouped PW loading requires --pw-mode stream "
                         "(auto is also okay when it selects stream)")
    if p.dw_blocks + n * p.go > min(p.wgt_capacity, wgt_kib*1024//base.WGT_BYTES):
        raise ValueError("DW weights plus one grouped PW slice do not fit WGT SRAM")
    if n * p.go > base.MAX_U16:
        raise ValueError("grouped PW DMA exceeds 16-bit x_size")
    old_uops = p.num_uops + p.gi + p.go
    uops = old_uops + (n-1)*p.go if p.pw_mode == "stream" else old_uops
    if uops > uop_depth:
        raise ValueError("grouped PW UOPs exceed UOP SRAM")
    # only stream mode is transformed; resident/--cb=16 is left unchanged
    pw_dmas = p.num_tiles * ((p.gi+n-1)//n) if p.pw_mode == "stream" else 1
    return n, uops, pw_dmas


def uop_labels(code: str) -> tuple[dict[str, int], list[tuple[int,int,int]]]:
    """Resolve label offsets exactly as assembler.makeLT() does."""
    labels: dict[str, int] = {}
    uops: list[tuple[int,int,int]] = []
    for raw in code.splitlines():
        line = raw.strip()
        m = re.fullmatch(r"([a-zA-Z_]\w*):", line)
        if m:
            if m.group(1) in labels:
                raise AssertionError(f"duplicate UOP label {m.group(1)}")
            labels[m.group(1)] = len(uops)
            continue
        m = re.fullmatch(r"(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", line)
        if m:
            uops.append(tuple(map(int, m.groups())))
    return labels, uops


def assembly(p: base.Plan, cb: int, dw_shift: int, pw_shift: int,
             zdw: int, zout: int, acc_kib: int = 128,
             wgt_kib: int = 256, uop_depth: int = 8192) -> str:
    """Patch Step-7 *only* at grouped WGT loads and PW GEMM UOP ranges."""
    n, new_uops, pw_dmas = validate_group(p, cb, wgt_kib, uop_depth)
    code = bias.assembly(p, dw_shift, pw_shift, zdw, zout, acc_kib, uop_depth)
    if n == 1:  # byte-for-byte identical to already verified Step 7
        return code

    old_uops = p.num_uops + p.gi + p.go
    extra: list[str] = []
    # Local slice 0 already uses the established pw_begin/pw_end range.
    # Append only n-1 new contiguous UOP ranges after Step 7's 386 UOPs.
    # The last range ends at the existing barrier_begin label, saving labels.
    for local in range(1, n):
        extra.append(f"pw_chunk{local}_begin:")
        for k in range(p.go):
            extra.append(f"{p.pixels+k}, 0, {p.dw_blocks + local*p.go+k}")
    extra.append("")
    code = bias.replace_exact(
        code, "barrier_begin:", "\n".join(extra)+"barrier_begin:", 1)
    code = bias.replace_exact(
        code,
        f"LOAD(UOP[0], MEM[{base.symbol('UOP_ADDR')}, {old_uops}])",
        f"LOAD(UOP[0], MEM[{base.symbol('UOP_ADDR')}, {new_uops}])", 1)
    code = bias.replace_exact(
        code,
        f"GEMM.RST(ACC[{old_uops}:{old_uops}])",
        f"GEMM.RST(ACC[{new_uops}:{new_uops}])", p.num_tiles)

    lines = code.splitlines()
    starts = [i for i,line in enumerate(lines) if re.fullmatch(r"# c_block=\d+ \(channels \d+\.\.\d+\)", line)]
    if len(starts) != p.num_tiles * p.gi:
        raise AssertionError(f"Expected {p.num_tiles*p.gi} channel blocks, got {len(starts)}")
    rewritten = lines[:starts[0]]
    for block_idx, start in enumerate(starts):
        end = starts[block_idx+1] if block_idx+1 < len(starts) else len(lines)
        part = lines[start:end]
        g = int(re.search(r"# c_block=(\d+)",part[0]).group(1))
        if g != block_idx % p.gi:
            raise AssertionError("Unexpected c_block ordering")
        local = g % n
        group_len = min(n, p.gi - (g-local))

        wgt_match = [i for i,s in enumerate(part) if s.startswith(f"LOAD(WGT[{p.dw_blocks}], MEM[")]
        if len(wgt_match) != 1:
            raise AssertionError(f"Expected one PW load per original c_block, g={g}")
        wi = wgt_match[0]
        expected = (
            f"LOAD(WGT[{p.dw_blocks}], MEM["
            f"{base.symbol('PW_ADDR', g*p.go)}, 1, {p.go}, {p.go}])"
        )
        if part[wi] != expected or part[wi+1] != "PUSH(LD->EX)":
            raise AssertionError(f"Unexpected original PW WGT/PUSH for g={g}")

        pw_for = [i for i,s in enumerate(part) if re.fullmatch(
            r"FOR \(\d+, \d+\) UOP \(pw_begin, pw_end\) FACTORS\([\d, ]+\)",s)]
        if len(pw_for) != 1:
            raise AssertionError(f"Expected one PW FOR for g={g}")
        pi = pw_for[0]
        if part[pi-1] != "POP(LD->EX)":
            raise AssertionError("Original PW GEMM lacks its PW load token")
        original_range = f"{p.pw_base}:{p.pw_base+p.go}"  # NOT uop IDs
        uop_base = p.qdw_idx - p.go  # stream PW UOP starts after 9*gi
        uop_old = f"{uop_base}:{uop_base+p.go}"
        original_gemm = f"GEMM(ACC[{uop_old}], INP[{uop_old}], WGT[{uop_old}])"
        if part[pi+1] != original_gemm:
            raise AssertionError("Unexpected PW GEMM UOP indices")

        if local == 0:
            part[wi] = (
                f"LOAD(WGT[{p.dw_blocks}], MEM["
                f"{base.symbol('PW_ADDR', g*p.go)}, 1, {group_len*p.go}, {group_len*p.go}])"
            )
        else:
            # Skip redundant WGT transfer and its LD->EX token. Previous
            # PW loads remain in WGT SRAM; previous GEMM's EX->LD token
            # guards reuse of input SRAM. The PW GEMM stays on Compute.
            part[wi] = None
            part[wi+1] = None
            part[pi-1] = None
            uop_start = old_uops + (local-1)*p.go
            uop_end = uop_start + p.go
            end_label = (
                f"pw_chunk{local+1}_begin" if local+1<n else "barrier_begin"
            )
            part[pi] = part[pi].replace(
                "UOP (pw_begin, pw_end)",
                f"UOP (pw_chunk{local}_begin, {end_label})")
            part[pi+1] = (
                f"GEMM(ACC[{uop_start}:{uop_end}], "
                f"INP[{uop_start}:{uop_end}], WGT[{uop_start}:{uop_end}])"
            )
        rewritten += [s for s in part if s is not None]

    code = "\n".join(rewritten)+"\n"
    labels, uops = uop_labels(code)
    if len(labels) > MAX_LABELS:
        raise ValueError(f"{len(labels)} labels exceed assembler MAX_LABELS={MAX_LABELS}")
    if len(uops) != new_uops or code.count("STOR(") != p.num_tiles:
        raise AssertionError("Unexpected UOP or STOR count")
    if code.count(f"LOAD(WGT[{p.dw_blocks}]") != pw_dmas:
        raise AssertionError("Unexpected grouped PW DMA count")
    if code.count("GEMM.DIAG(") != p.num_tiles*p.gi:
        raise AssertionError("Unexpected DW GEMM count")
    if code.count("GEMM(ACC[") != p.num_tiles*p.gi:
        raise AssertionError("Unexpected PW GEMM count")
    return code


def simulate_grouped(p: base.Plan, n: int, buffers: dict[str,bytes],
                     dw_shift: int, pw_shift: int, zdw: int, zout: int) -> np.ndarray:
    """Independent group/cache-level numerical check on generated packed buffers.

    Reconstruct each WGT SRAM transfer and address each local group's weights
    from the corresponding portion of that transfer, as hardware PW UOPs do.
    This validates packing and new grouped PW address calculations. It is not
    a substitute for executing the actual GEMM/LD dependency graph in C++.
    """
    H,W,gi,go,th,tw = p.height,p.width,p.gi,p.go,p.tile_h,p.tile_w
    x=np.frombuffer(buffers["padded_input.bin"],np.int8).reshape(gi,H+2,W+2,base.B)
    dw=np.frombuffer(buffers["dw_weights.bin"],np.int8)[:gi*9*base.B].reshape(gi,9,base.B)
    pw=np.frombuffer(buffers["pw_weights.bin"],np.int8).reshape(gi,go,base.B,base.B)
    bd=np.frombuffer(buffers["bias_dw.bin"],"<i4").reshape(gi,base.B)
    bp=np.frombuffer(buffers["bias_pw.bin"],"<i4").reshape(go,base.B)
    result=np.empty((H,W,p.cout),np.int8)
    npix=th*tw
    for y0 in range(0,H,th):
        for x0 in range(0,W,tw):
            acc=np.broadcast_to(bp.reshape(1,go,base.B),(npix,go,base.B)).astype(np.int64).copy()
            for group_start in range(0,gi,n):
                group_size=min(n,gi-group_start)
                # Simulate one grouped DMA into WGT[dw_blocks:...].
                wgt_sram = np.ascontiguousarray(pw[group_start:group_start+group_size])
                for local in range(group_size):
                    g=group_start+local
                    patch=x[g,y0:y0+th+2,x0:x0+tw+2].astype(np.int64)
                    d=np.broadcast_to(bd[g].reshape(1,1,base.B),(th,tw,base.B)).astype(np.int64).copy()
                    for dy in range(3):
                        for dx in range(3):
                            d += patch[dy:dy+th,dx:dx+tw] * dw[g,dy*3+dx].astype(np.int64)
                    d=np.clip((d>>dw_shift)+zdw,-128,127).astype(np.int8).reshape(npix,base.B)
                    # Critical local WGT address: [local*go : (local+1)*go].
                    pw_local=wgt_sram[local]
                    acc+=np.einsum("pi,koi->pko",d.astype(np.int64),pw_local.astype(np.int64))
            output=np.clip((acc.reshape(npix,p.cout)>>pw_shift)+zout,-128,127).astype(np.int8)
            result[y0:y0+th,x0:x0+tw]=output.reshape(th,tw,p.cout)
    return result


def generate(root: Path, case: str, height: int, width: int, tile_h: int,
             tile_w: int, cin: int, cout: int, cb: int = 32, seed: int = 2026,
             zx: int = 7, zdw: int = -5, zout: int = 11,
             dw_shift: int = 3, pw_shift: int = 5, pw_mode: str = "auto",
             inp_kib: int = 32, wgt_kib: int = 256,
             acc_kib: int = 128, uop_depth: int = 8192,
             arrays: tuple[np.ndarray,...] | None = None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",case):
        raise ValueError("Invalid case name")
    if any(not -128 <= z <= 127 for z in (zx,zdw,zout)):
        raise ValueError("INT8 zero-point out of range")
    if not 1<=dw_shift<=15 or not 1<=pw_shift<=15:
        raise ValueError("shifts must be within 1..15")
    p=base.make_plan(height,width,tile_h,tile_w,cin,cout,pw_mode,
                     inp_kib,wgt_kib,acc_kib,uop_depth)
    n,new_uops,num_pw_loads=validate_group(p,cb,wgt_kib,uop_depth)
    bias.acc_layout(p,acc_kib)
    original, expected=base.tensors(p,seed,zx,zdw,zout,dw_shift,pw_shift,arrays=arrays)
    reference=base.simulate_packed(p,original,dw_shift,pw_shift,zdw,zout)
    if not np.array_equal(expected,reference):
        raise AssertionError("Original Step 7 mathematical reference mismatch")
    compact=bias.compact_bias_buffers(p,original)
    if p.pw_mode=="stream":
        grouped=simulate_grouped(p,n,compact,dw_shift,pw_shift,zdw,zout)
        if not np.array_equal(expected,grouped):
            raise AssertionError("Grouped WGT SRAM calculation mismatch")
    code=assembly(p,cb,dw_shift,pw_shift,zdw,zout,acc_kib,wgt_kib,uop_depth)
    cfg=base.build_config(p,code)
    cfg["max_uops"]=new_uops
    out=root/"experiments/quantization"/case
    asm=root/"experimental/assembly/quantization"/(case+".asm")
    out.mkdir(parents=True,exist_ok=True)
    asm.parent.mkdir(parents=True,exist_ok=True)
    for name,payload in compact.items():
        (out/name).write_bytes(payload)
    asm.write_text(compact_assembly(code),encoding="utf-8")
    (out/"config.json").write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf-8")
    labels,_=uop_labels(code)
    print(f"Shape: {height}x{width}x{cin} -> {cout}; tile={tile_h}x{tile_w}; mode={p.pw_mode}")
    print(f"Cb transfer group={cb} channels, {n} x Cb16; PW LOAD count={num_pw_loads}")
    print(f"PW DMA size={min(n,p.gi)*p.go*base.WGT_BYTES} B; PW payload total={p.pw_load_bytes} B")
    print(f"Instructions={base.instruction_count(code)}, UOPs={new_uops}, labels={len(labels)}")
    print(f"Expected DW MACs={p.dw_mac}, PW MACs={p.pw_mac}")
    print(f"Expected output={expected.nbytes} B; CPU / grouped PW WGT: PASS")
    print(f"Assembly: {asm.relative_to(root)}")
    print(f"Config: {(out/'config.json').relative_to(root)}")
    print("Run:")
    print(f"./run.sh {asm.relative_to(root)} {out.relative_to(root)}/config.json --dry-run")
    print(f"./run.sh {asm.relative_to(root)} {out.relative_to(root)}/config.json")
    return p,asm,out


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,default=Path.cwd())
    a.add_argument("--case",default="Q_os_grouped_small")
    a.add_argument("--height",type=int,default=2)
    a.add_argument("--width",type=int,default=4)
    a.add_argument("--tile-h",type=int,default=2)
    a.add_argument("--tile-w",type=int,default=2)
    a.add_argument("--cin",type=int,default=64)
    a.add_argument("--cout",type=int,default=32)
    a.add_argument("--cb",type=int,default=32,
                   help="PW transfer group in channels (16,32,64,...); inner GEMMs stay Cb=16")
    a.add_argument("--seed",type=int,default=2026)
    a.add_argument("--zx",type=int,default=7)
    a.add_argument("--zdw",type=int,default=-5)
    a.add_argument("--zout",type=int,default=11)
    a.add_argument("--dw-shift",type=int,default=3)
    a.add_argument("--pw-shift",type=int,default=5)
    a.add_argument("--pw-mode",choices=["auto","stream","resident"],default="stream")
    a.add_argument("--inp-kib",type=int,default=32)
    a.add_argument("--wgt-kib",type=int,default=256)
    a.add_argument("--acc-kib",type=int,default=128)
    a.add_argument("--uop-depth",type=int,default=8192)
    args=a.parse_args()
    try:
        generate(args.root.resolve(),args.case,args.height,args.width,args.tile_h,
                 args.tile_w,args.cin,args.cout,args.cb,args.seed,args.zx,args.zdw,
                 args.zout,args.dw_shift,args.pw_shift,args.pw_mode,
                 args.inp_kib,args.wgt_kib,args.acc_kib,args.uop_depth)
    except (ValueError,AssertionError) as err:
        a.error(str(err))


if __name__=="__main__":
    main()
