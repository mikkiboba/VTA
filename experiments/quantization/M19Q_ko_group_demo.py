#!/usr/bin/env python3
"""Step 10: Ko-group-major DW3x3 + PW1x1 output-stationary scheduling.

No new ISA operations. PW weights for one Ko group stay in WGT SRAM while
iterating over every spatial tile. DW is recomputed once per Ko group; output
is stored row-wise with the correct per-pixel channel stride. INT8 affine
quantization, bias corrections, physical buffers and dependency tokens match
Step 7/9. See README_STEP10.md for limitations and comparison methodology.

Requires the verified Step-5 M19Q_spatial_tiling_compare.py and fixed Step-7
M19Q_bias_broadcast_demo.py in experiments/quantization/.

The Python CPU/packing and structural checks are NOT a C++ VTA FSIM pass.
"""

from __future__ import annotations
from asm_syntax import compact_assembly

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import M19Q_spatial_tiling_compare as base
import M19Q_bias_broadcast_demo as bias

MAX_LABELS = 128


@dataclass(frozen=True)
class KoLayout:
    ko: int
    groups: int
    pw_uop: int
    qdw_uop: int
    qpw_uop: int
    init_dw_uop: int
    init_pw_uop: int
    total_uops: int
    dw_scratch: int
    pw_scratch: int
    acc_end: int


def make_layout(p: base.Plan, ko_channels: int, *, acc_kib: int = 128,
                wgt_kib: int = 256, uop_depth: int = 8192) -> KoLayout:
    """ko_channels counts INT8 output channels, not VTA 16-lane vectors."""
    if ko_channels < 16 or ko_channels % base.B:
        raise ValueError("Ko must be a positive multiple of 16 channels")
    if ko_channels > p.cout or p.cout % ko_channels:
        raise ValueError("This initial Ko experiment requires Ko to divide cout")
    if p.pw_mode != 'stream':
        raise ValueError("Ko-major generator requires --pw-mode stream")
    ko = ko_channels // base.B
    if p.dw_blocks + p.gi * ko > min(p.wgt_capacity, wgt_kib * 1024 // base.WGT_BYTES):
        raise ValueError("DW weights + Ko-group PW weights exceed WGT SRAM")
    npix = p.pixels
    dw_scratch = npix * (1 + ko)
    pw_scratch = dw_scratch + p.gi
    acc_end = pw_scratch + ko
    acc_depth = acc_kib * 1024 // base.ACC_BYTES
    if acc_end > acc_depth or acc_end > 2048:
        raise ValueError("DW/PW accumulators + bias scratch exceed ACC SRAM or 11-bit ACC UOP address")
    if p.tile_w * ko >= acc_depth:
        raise ValueError("PW GEMM destination FACTORS exceed ACC index width")
    if max(p.tile_w * ko, npix*ko, npix) > base.MAX_U16:
        raise ValueError("PW stride or output group dimensions out of range")
    pw_uop = 9 * p.gi
    qdw = pw_uop + p.gi * ko
    qpw = qdw + 1
    init_dw = qpw + 1
    init_pw = init_dw + p.gi
    end = init_pw + ko
    if end > uop_depth:
        raise ValueError("Ko-group UOP count exceeds UOP SRAM")
    return KoLayout(ko, p.go // ko, pw_uop, qdw, qpw, init_dw,
                    init_pw, end, dw_scratch, pw_scratch, acc_end)


def emit_assembly(p: base.Plan, l: KoLayout, *, dw_shift: int = 3,
                  pw_shift: int = 5, zdw: int = -5, zout: int = 11) -> str:
    """Emit independent Ko-major schedule using the verified VTA syntax."""
    th, tw, gi, go, ko, npix = p.tile_h, p.tile_w, p.gi, p.go, l.ko, p.pixels
    wp, hp = p.width+2, p.height+2
    lines: list[str] = [
        f"# Step 10 Ko-major: H={p.height} W={p.width} C={p.cin} K={p.cout}; tile={th}x{tw}, Ko={ko*16}",
        f"# Ko groups={l.groups}; WGT[0:{p.dw_blocks})=DW, WGT[{p.dw_blocks}:{p.dw_blocks+gi*ko})=PW",
        f"# ACC DW [0:{npix}), PW [{npix}:{l.dw_scratch}), bias DW [{l.dw_scratch}:{l.pw_scratch}), bias PW [{l.pw_scratch}:{l.acc_end})",
        "# 3x3 same-padding NCHW16 input; split output group requires row-wise strided STOR.",
    ]
    # DW 9 taps per channel block. Boundary labels are shared (one per block).
    for g in range(gi):
        lines.append(f"dw{g}_begin:")
        for dy in range(3):
            for dx in range(3):
                lines.append(f"0, {dy*(tw+2)+dx}, {9*g+dy*3+dx}")
    lines.extend(["dw_end:", ""])
    # One UOP range per input channel block, for all channels in the current
    # Ko group. PW weights are resident at WGT[dw_blocks + g*ko + k].
    for g in range(gi):
        lines.append(f"pw{g}_begin:")
        for k in range(ko):
            lines.append(f"{npix+k}, 0, {p.dw_blocks + g*ko + k}")
    lines.extend(["pw_end:", ""])
    lines.extend(["qdw_begin:", "0, 0, 0", "qdw_end:",
                  "qpw_begin:", f"{npix}, 0, 0", "qpw_end:", ""])
    for g in range(gi):
        lines.extend([f"init_dw{g}_begin:", f"0, {l.dw_scratch+g}, 0"])
    lines.extend(["init_dw_end:", "init_pw_begin:"])
    for k in range(ko):
        lines.append(f"{npix+k}, {l.pw_scratch+k}, 0")
    lines.extend(["init_pw_end:", "barrier_begin:", "barrier_end:", ""])
    lines.extend([
        f"LOAD(UOP[0], MEM[{base.symbol('UOP_ADDR')}, {l.total_uops}])",
        f"LOAD(WGT[0], MEM[{base.symbol('DW_ADDR')}, 1, {p.dw_blocks}, {p.dw_blocks}])",
        f"LOAD(ACC[{l.dw_scratch}], MEM[{base.symbol('BDW_ADDR')}, 1, {gi}, {gi}])",
        "",
    ])

    def empty_store_barrier() -> None:
        # Compute waits for ST before overwriting PW accumulator tile.
        lines.extend(["POP(ST->EX)",
                      "FOR (1, 1) UOP (barrier_begin, barrier_end)",
                      f"GEMM.RST(ACC[{l.total_uops}:{l.total_uops}])"])

    # All EX->LD pushes are paired with POP(EX->LD) before the next LD use;
    # maintain a live-token model so neither deadlocks nor unsafe reuse appear.
    ex_ld_pending = False
    last_group = l.groups - 1
    for group in range(l.groups):
        k0 = group*ko
        lines.append(f"# Ko group {group+1}/{l.groups}: output channels {k0*16}..{(k0+ko)*16-1}")
        if ex_ld_pending:
            lines.append("POP(EX->LD)")
            ex_ld_pending = False
        # Preload every input group's slice of the selected output-channel group.
        # PW DRAM layout is [gi, go, 16, 16], consecutive k within each g.
        # WGT stays unchanged for ALL spatial tiles of this Ko group.
        for g in range(gi):
            lines.append(
                f"LOAD(WGT[{p.dw_blocks+g*ko}], MEM["
                f"{base.symbol('PW_ADDR', g*go+k0)}, 1, {ko}, {ko}])")
        # Each corrected PW bias vector is loaded only once per Ko group.
        lines.extend([
            f"LOAD(ACC[{l.pw_scratch}], MEM[{base.symbol('BPW_ADDR',k0)}, 1, {ko}, {ko}])",
            "",
        ])
        tile_idx = 0
        for y0 in range(0,p.height,th):
            for x0 in range(0,p.width,tw):
                lines.append(f"# Ko={group} tile={tile_idx} y0={y0} x0={x0}")
                # Between consecutive tiles, previous STORs must finish before
                # resetting/reusing the on-chip output accumulators.
                if tile_idx:
                    empty_store_barrier()
                bias_range = f"{l.init_pw_uop}:{l.total_uops}"
                lines.extend([
                    f"FOR ({npix}, 1) UOP (init_pw_begin, init_pw_end) FACTORS({ko}, 0, 0, 0, 0, 0)",
                    f"GEMM.RST(ACC[{bias_range}])",
                    f"FOR ({npix}, 1) UOP (init_pw_begin, init_pw_end) FACTORS({ko}, 0, 0, 0)",
                    f"ALU.ADD(DST[{bias_range}], SRC[{bias_range}])",
                ])
                for g in range(gi):
                    if ex_ld_pending:
                        lines.append("POP(EX->LD)")
                        ex_ld_pending = False
                    inp_offset = g * hp * wp + y0 * wp + x0
                    lines.extend([
                        f"# ko_group={group} c_block={g} tile={tile_idx}",
                        f"LOAD(INP[0], MEM[{base.symbol('INP_ADDR', inp_offset)}, {th+2}, {tw+2}, {wp}])",
                        "PUSH(LD->EX)",
                    ])
                    dw_range = f"{l.init_dw_uop+g}:{l.init_dw_uop+g+1}"
                    next_dw_label = f"init_dw{g+1}_begin" if g+1<gi else "init_dw_end"
                    lines.extend([
                        f"FOR ({npix}, 1) UOP (init_dw{g}_begin, {next_dw_label}) FACTORS(1, 0, 0, 0, 0, 0)",
                        f"GEMM.RST(ACC[{dw_range}])",
                        f"FOR ({npix}, 1) UOP (init_dw{g}_begin, {next_dw_label}) FACTORS(1, 0, 0, 0)",
                        f"ALU.ADD(DST[{dw_range}], SRC[{dw_range}])",
                        "POP(LD->EX)",
                        f"FOR ({th}, {tw}) UOP (dw{g}_begin, {f'dw{g+1}_begin' if g+1<gi else 'dw_end'}) "
                        f"FACTORS({tw}, 1, {tw+2}, 1, 0, 0)",
                        f"GEMM.DIAG(ACC[{g*9}:{(g+1)*9}], INP[{g*9}:{(g+1)*9}], WGT[{g*9}:{(g+1)*9}])",
                    ])
                    lines.extend(base.quant_asm("qdw",l.qdw_uop,npix,dw_shift,zdw))
                    lines.append(f"ACC_TO_INP(INP[0], ACC[0], {npix})")
                    pw_lo=l.pw_uop+g*ko
                    pw_hi=pw_lo+ko
                    lines.extend([
                        f"FOR ({th}, {tw}) UOP (pw{g}_begin, {f'pw{g+1}_begin' if g+1<gi else 'pw_end'}) "
                        f"FACTORS({tw*ko}, {ko}, {tw}, 1, 0, 0)",
                        f"GEMM(ACC[{pw_lo}:{pw_hi}], INP[{pw_lo}:{pw_hi}], WGT[{pw_lo}:{pw_hi}])",
                    ])
                    # Even at the group boundary, ensure next Ko preload cannot
                    # overwrite live WGT until the final GEMM is complete.
                    global_last = (group == last_group and tile_idx == p.num_tiles-1 and g == gi-1)
                    if not global_last:
                        lines.append("PUSH(EX->LD)")
                        ex_ld_pending = True
                    lines.append("")
                lines.extend(base.quant_asm("qpw",l.qpw_uop,npix*ko,pw_shift,zout))
                # A PUSH is attached to the preceding INSTRUCTION, while a POP
                # is attached to the following instruction. One EX->ST token
                # releases the first STOR; subsequent row STORs are ordered
                # by the ST queue's own FIFO. The last STOR signals completion
                # of the whole tile to EX through ST->EX.
                lines.append("PUSH(EX->ST)")
                # TruncStore SRAM values are contiguous while DRAM output is
                # [H,W,go] with go channel blocks per spatial position.
                # One STORE per spatial tile ROW is necessary: y iterates over
                # pixel columns, x over Ko output vectors per pixel.
                for local_row in range(th):
                    dram_offset = ((y0+local_row)*p.width+x0)*go+k0
                    sram_offset = npix + local_row*tw*ko
                    if local_row == 0:
                        lines.append("POP(EX->ST)")
                    lines.append(
                        f"STOR(MEM[{base.symbol('OUT_ADDR',dram_offset)}, "
                        f"{tw}, {ko}, {go}], ACC[{sram_offset}])"
                    )
                lines.extend(["PUSH(ST->EX)", ""])
                tile_idx+=1
        # Always finish all stores before reusing PW accumulator SRAM for
        # the next Ko group. For the last group this guards FINISH as well.
        empty_store_barrier()
        lines.append("")
    if ex_ld_pending:
        raise AssertionError("Unconsumed EX->LD token at end of assembly")
    lines.extend(["FINISH", ""])
    code='\n'.join(lines)
    check_assembly(p,l,code)
    return code


def parse_uops(code: str) -> tuple[dict[str,int],list[tuple[int,int,int]]]:
    labels:dict[str,int]={}
    entries:list[tuple[int,int,int]]=[]
    for raw in code.splitlines():
        line=raw.strip()
        mt=re.fullmatch(r"([A-Za-z_]\w*):",line)
        if mt:
            key=mt.group(1)
            if key in labels: raise AssertionError("duplicate label "+key)
            labels[key]=len(entries)
        elif re.fullmatch(r"\d+\s*,\s*\d+\s*,\s*\d+",line):
            entries.append(tuple(map(int,re.findall(r"\d+",line))))
    return labels,entries


def check_assembly(p:base.Plan,l:KoLayout,code:str) -> None:
    labels,uops=parse_uops(code)
    if len(labels)>MAX_LABELS:
        raise ValueError(f"Assembler label table overflow ({len(labels)}>{MAX_LABELS})")
    assert len(uops)==l.total_uops,(len(uops),l.total_uops)
    assert code.count("STOR(")==p.num_tiles*l.groups*p.tile_h
    assert code.count("GEMM.DIAG(")==p.num_tiles*p.gi*l.groups
    assert code.count("GEMM(ACC[")==p.num_tiles*p.gi*l.groups
    assert code.count("LOAD(WGT[")==1+p.gi*l.groups
    assert code.count("LOAD(INP[")==p.num_tiles*p.gi*l.groups
    assert code.count("PUSH(EX->LD)")==code.count("POP(EX->LD)")
    assert code.count("PUSH(LD->EX)")==code.count("POP(LD->EX)")
    assert code.count("PUSH(EX->ST)")==code.count("POP(EX->ST)")
    assert code.count("PUSH(ST->EX)")==code.count("POP(ST->EX)")
    assert base.instruction_count(code)<=base.MAX_INSNS
    for g in range(p.gi):
        for k in range(l.ko):
            assert uops[l.pw_uop+g*l.ko+k] == (p.pixels+k,0,p.dw_blocks+g*l.ko+k)
    for g in range(p.gi):
        assert uops[l.init_dw_uop+g] == (0,l.dw_scratch+g,0)
    for k in range(l.ko):
        assert uops[l.init_pw_uop+k] == (p.pixels+k,l.pw_scratch+k,0)
    assert l.acc_end*base.ACC_BYTES <= 128*1024
    assert code.endswith("FINISH\n")


def simulate_ko_grouped(p:base.Plan,l:KoLayout,buffers:dict[str,bytes],
                        dw_shift:int,pw_shift:int,zdw:int,zout:int) -> np.ndarray:
    """Independent Ko-major packed-buffer CPU check; not the VTA C++ simulator."""
    H,W,gi,go,th,tw=p.height,p.width,p.gi,p.go,p.tile_h,p.tile_w
    x=np.frombuffer(buffers["padded_input.bin"],np.int8).reshape(gi,H+2,W+2,base.B)
    dw=np.frombuffer(buffers["dw_weights.bin"],np.int8)[:gi*9*base.B].reshape(gi,9,base.B)
    pw=np.frombuffer(buffers["pw_weights.bin"],np.int8).reshape(gi,go,base.B,base.B)
    bd=np.frombuffer(buffers["bias_dw.bin"],"<i4").reshape(gi,base.B)
    bp=np.frombuffer(buffers["bias_pw.bin"],"<i4").reshape(go,base.B)
    output=np.empty((H,W,go,base.B),np.int8)
    for group in range(l.groups):
        k0=group*l.ko
        pw_group=pw[:,k0:k0+l.ko]
        for y0 in range(0,H,th):
            for x0 in range(0,W,tw):
                accumulator=np.broadcast_to(bp[k0:k0+l.ko],(th,tw,l.ko,base.B)).astype(np.int64).copy()
                for g in range(gi):
                    patch=x[g,y0:y0+th+2,x0:x0+tw+2].astype(np.int64)
                    intermediate=np.broadcast_to(bd[g],(th,tw,base.B)).astype(np.int64).copy()
                    for dy in range(3):
                        for dx in range(3):
                            intermediate += (patch[dy:dy+th,dx:dx+tw] * dw[g,dy*3+dx])
                    intermediate=np.clip((intermediate>>dw_shift)+zdw,-128,127).astype(np.int8)
                    accumulator+=np.einsum('hwi,koi->hwko',intermediate.astype(np.int64),pw_group[g].astype(np.int64))
                quant=np.clip((accumulator>>pw_shift)+zout,-128,127).astype(np.int8)
                output[y0:y0+th,x0:x0+tw,k0:k0+l.ko] = quant
    return output.reshape(H,W,p.cout)


def predicted_profile(p:base.Plan,l:KoLayout) -> dict[str,int]:
    return {
        'inp_load_nbytes':p.num_tiles*p.gi*l.groups*(p.tile_h+2)*(p.tile_w+2)*base.INP_BYTES,
        'wgt_load_nbytes':p.dw_blocks*base.WGT_BYTES+p.gi*p.go*base.WGT_BYTES,
        'acc_load_nbytes':(p.gi+p.go)*base.ACC_BYTES,
        'uop_load_nbytes':l.total_uops*4,
        'out_store_nbytes':p.height*p.width*p.cout,
        'diag_mac_counter':p.dw_mac*l.groups,
        'dense_mac_counter':p.pw_mac,
        'alu_counter':4*p.num_tiles*(p.gi*l.groups*p.pixels+p.pixels*p.go)
                      +p.num_tiles*(p.gi*l.groups*p.pixels+p.pixels*p.go),
        'gemm_counter':p.num_tiles*(p.gi*l.groups*p.pixels*9+p.gi*p.pixels*p.go),
        'num_dma':3+l.groups+p.gi*l.groups+p.num_tiles*p.gi*l.groups+p.num_tiles*l.groups*p.tile_h,
        'pw_loads':p.gi*l.groups,
        'stores':p.num_tiles*l.groups*p.tile_h,
    }


def generate(root:Path,case:str,height:int,width:int,tile_h:int,tile_w:int,
             cin:int,cout:int,ko:int=256,seed:int=2026,zx:int=7,zdw:int=-5,
             zout:int=11,dw_shift:int=3,pw_shift:int=5,pw_mode:str='stream',
             inp_kib:int=32,wgt_kib:int=256,acc_kib:int=128,uop_depth:int=8192,
             arrays:tuple[np.ndarray,...]|None=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",case):
        raise ValueError('Invalid case name')
    if pw_mode!='stream':
        raise ValueError('Use --pw-mode stream for the Ko-major experiment')
    if not all(-128<=z<=127 for z in (zx,zdw,zout)):
        raise ValueError('INT8 zero point out of range')
    if not all(1<=s<=15 for s in (dw_shift,pw_shift)):
        raise ValueError('shift out of range')
    p=base.make_plan(height,width,tile_h,tile_w,cin,cout,'stream',inp_kib,wgt_kib,acc_kib,uop_depth)
    layout=make_layout(p,ko,acc_kib=acc_kib,wgt_kib=wgt_kib,uop_depth=uop_depth)
    blobs,expected=base.tensors(p,seed,zx,zdw,zout,dw_shift,pw_shift,arrays=arrays)
    assert np.array_equal(base.simulate_packed(p,blobs,dw_shift,pw_shift,zdw,zout),expected)
    compact=bias.compact_bias_buffers(p,blobs)
    independent=simulate_ko_grouped(p,layout,compact,dw_shift,pw_shift,zdw,zout)
    if not np.array_equal(expected,independent):
        raise AssertionError('Ko-major independent packed CPU calculation differs from CPU reference')
    code=emit_assembly(p,layout,dw_shift=dw_shift,pw_shift=pw_shift,zdw=zdw,zout=zout)
    cfg=base.build_config(p,code)
    cfg['max_uops']=layout.total_uops
    datadir=root/'experiments/quantization'/case
    asm=root/'experimental/assembly/quantization'/(case+'.asm')
    datadir.mkdir(parents=True,exist_ok=True)
    asm.parent.mkdir(parents=True,exist_ok=True)
    for name,payload in compact.items():
        (datadir/name).write_bytes(payload)
    (datadir/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    asm.write_text(compact_assembly(code),encoding='utf-8')
    profile=predicted_profile(p,layout)
    print(f'Shape: {height}x{width}x{cin} -> {cout}; tile={tile_h}x{tile_w}; Ko={ko}, groups={layout.groups}')
    print(f'WGT PW resident per group: {p.gi*layout.ko*base.WGT_BYTES} B; DW {p.dw_blocks*base.WGT_BYTES} B')
    print(f'ACC used: {layout.acc_end*base.ACC_BYTES}/{acc_kib*1024} B; labels: {len(parse_uops(code)[0])}')
    print(f'Instructions: {base.instruction_count(code)}, UOPs: {layout.total_uops}, PW LOADs: {profile["pw_loads"]}, STORES: {profile["stores"]}')
    print(f'Predicted profiler bytes: {sum(profile[k] for k in ("inp_load_nbytes","wgt_load_nbytes","acc_load_nbytes","uop_load_nbytes","out_store_nbytes"))}')
    print(f'Expected DenseMAC={profile["dense_mac_counter"]}, DiagMAC={profile["diag_mac_counter"]}, ALU={profile["alu_counter"]}')
    print(f'PASS: CPU reference matches independent Ko-major packed calculation ({expected.nbytes} bytes).')
    print('NOTE: assembly, dependencies and profiler predictions NOT verified by C++ FSIM yet.')
    print(f'Assembly: {asm.relative_to(root)}')
    print(f'Config: {datadir.relative_to(root)}/config.json')
    print('Run:')
    print(f'./run.sh {asm.relative_to(root)} {datadir.relative_to(root)}/config.json --dry-run')
    print(f'./run.sh {asm.relative_to(root)} {datadir.relative_to(root)}/config.json')
    return p,layout,asm,datadir


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--case',default='Q_ko_small')
    ap.add_argument('--height',type=int,default=2)
    ap.add_argument('--width',type=int,default=4)
    ap.add_argument('--tile-h',type=int,default=2)
    ap.add_argument('--tile-w',type=int,default=2)
    ap.add_argument('--cin',type=int,default=64)
    ap.add_argument('--cout',type=int,default=32)
    ap.add_argument('--ko',type=int,default=16,help='output channels resident per Ko group (multiple of 16)')
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--zx',type=int,default=7)
    ap.add_argument('--zdw',type=int,default=-5)
    ap.add_argument('--zout',type=int,default=11)
    ap.add_argument('--dw-shift',type=int,default=3)
    ap.add_argument('--pw-shift',type=int,default=5)
    ap.add_argument('--pw-mode',choices=['stream'],default='stream')
    ap.add_argument('--inp-kib',type=int,default=32)
    ap.add_argument('--wgt-kib',type=int,default=256)
    ap.add_argument('--acc-kib',type=int,default=128)
    ap.add_argument('--uop-depth',type=int,default=8192)
    a=ap.parse_args()
    try:
        generate(a.root.resolve(),a.case,a.height,a.width,a.tile_h,a.tile_w,
                 a.cin,a.cout,a.ko,a.seed,a.zx,a.zdw,a.zout,a.dw_shift,a.pw_shift,
                 a.pw_mode,a.inp_kib,a.wgt_kib,a.acc_kib,a.uop_depth)
    except (ValueError,AssertionError) as e:
        ap.error(str(e))

if __name__=='__main__':
    main()
