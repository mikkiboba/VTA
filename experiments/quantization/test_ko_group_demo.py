#!/usr/bin/env python3
"""Structural / numerical checks for Step 10 Ko-major. Not a VTA C++ test."""

import argparse
import hashlib
import re
import tempfile
from pathlib import Path

import numpy as np
import M19Q_spatial_tiling_compare as base
import M19Q_bias_broadcast_demo as bias
import M19Q_ko_group_demo as ko


def stores_reach_each_output_once(p, l, asm):
    """Reconstruct VTA TruncStore y/x addressing for EVERY 16-byte vector."""
    found = re.findall(
        r"^STOR\(MEM\[@OUT_ADDR(?:\+(\d+))?@, (\d+), (\d+), (\d+)\], ACC\[(\d+)\]\)$",
        asm, re.M)
    assert len(found) == p.num_tiles*l.groups*p.tile_h, (len(found),p.num_tiles*l.groups*p.tile_h)
    seen=np.zeros((p.height*p.width*p.go,), dtype=np.int16)
    for offs, ys, xs, stride, sram in found:
        d0=int(offs or 0)
        ys,xs,stride,sram=map(int,(ys,xs,stride,sram))
        assert xs==l.ko and ys==p.tile_w and stride==p.go
        for y in range(ys):
            for x in range(xs):
                di=d0+y*stride+x
                si=sram+y*xs+x
                assert 0<=di<len(seen),('DRAM OOB',di)
                assert p.pixels<=si<l.dw_scratch,('ACC OOB',si)
                pixel,k = divmod(di,p.go)
                global_y,global_x = divmod(pixel,p.width)
                tile_y0=(global_y//p.tile_h)*p.tile_h
                tile_x0=(global_x//p.tile_w)*p.tile_w
                group_k0=(k//l.ko)*l.ko
                expected_si = (p.pixels +
                    ((global_y-tile_y0)*p.tile_w + global_x-tile_x0)*l.ko +
                    (k-group_k0))
                assert si == expected_si, ('wrong ACC vector for output', di, si, expected_si)
                seen[di]+=1
    assert np.all(seen==1),f'missing/duplicated output vectors: {np.unique(seen,return_counts=True)}'


def pw_loads_are_disjoint_and_complete(p,l,asm):
    """Each [g,k] packed PW block loads exactly once across all Ko groups."""
    loads=re.findall(
        r'^LOAD\(WGT\[(\d+)\], MEM\[@PW_ADDR(?:\+(\d+))?@, 1, (\d+), (\d+)\]\)$',
        asm,re.M)
    assert len(loads)==p.gi*l.groups
    mapped=set()
    for dst, offset, count, stride in loads:
        dst,offset,count,stride=int(dst),int(offset or 0),int(count),int(stride)
        assert count==l.ko and stride==l.ko
        g,k0=divmod(offset,p.go)
        assert 0<=g<p.gi and k0%l.ko==0 and 0<=k0<p.go
        assert dst==p.dw_blocks+g*l.ko
        for k in range(k0,k0+l.ko):
            assert (g,k) not in mapped
            mapped.add((g,k))
    assert len(mapped)==p.gi*p.go


def store_dependency_blocks(p, l, asm):
    """Check dependencies for 2-D row stores against assembler PUSH/POP rules.

    This is a static parser-shape check, not execution in the VTA C++ simulator.
    """
    lines = [line.strip() for line in asm.splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    expected_tiles = p.num_tiles * l.groups
    assert lines.count('PUSH(EX->ST)') == expected_tiles
    assert lines.count('POP(EX->ST)') == expected_tiles
    assert lines.count('PUSH(ST->EX)') == expected_tiles
    assert lines.count('POP(ST->EX)') == expected_tiles
    # An EX->ST push attaches to the preceding compute operation; the
    # corresponding POP must attach to the FIRST store. Then STORs are FIFO.
    for i, line in enumerate(lines):
        if line == 'PUSH(EX->ST)':
            assert i > 0 and lines[i-1].startswith('ALU.MIN('), (i, lines[i-1])
            assert i+2 < len(lines) and lines[i+1] == 'POP(EX->ST)'
            assert lines[i+2].startswith('STOR(')
        elif line == 'POP(EX->ST)':
            assert i+1 < len(lines) and lines[i+1].startswith('STOR(')
        elif line == 'PUSH(ST->EX)':
            assert i > 0 and lines[i-1].startswith('STOR(')
        # PUSH(EX->ST) immediately following a STOR is invalid per assembler.
        if line.startswith('STOR('):
            assert i+1 < len(lines) and lines[i+1] != 'PUSH(EX->ST)'
    # The number of STORE operations is tile_height per tile and Ko group.
    assert sum(line.startswith('STOR(') for line in lines) == expected_tiles * p.tile_h


def numerical_case(h,w,th,tw,cin,cout,group,seed):
    p=base.make_plan(h,w,th,tw,cin,cout,'stream')
    l=ko.make_layout(p,group)
    blobs,expected=base.tensors(p,seed,7,-5,11,3,5)
    compact=bias.compact_bias_buffers(p,blobs)
    got=ko.simulate_ko_grouped(p,l,compact,3,5,-5,11)
    assert np.array_equal(expected,got)
    asm=ko.emit_assembly(p,l,dw_shift=3,pw_shift=5,zdw=-5,zout=11)
    labels,uops=ko.parse_uops(asm)
    assert len(labels)<=128
    assert len(uops)==l.total_uops
    stores_reach_each_output_once(p,l,asm)
    pw_loads_are_disjoint_and_complete(p,l,asm)
    store_dependency_blocks(p,l,asm)
    # Verify MAC and total DMA counters are consistent with actual assembly.
    profile=ko.predicted_profile(p,l)
    assert profile['diag_mac_counter']==p.dw_mac*l.groups
    assert profile['dense_mac_counter']==p.pw_mac
    assert profile['num_dma'] == asm.count('LOAD(')+asm.count('STOR(')
    assert profile['pw_loads']==p.gi*l.groups
    assert profile['stores']==len(re.findall(r'^STOR\(',asm,re.M))
    # Verify all FOR ranges resolve to the indices declared by labels.
    for uop_bgn,uop_end in re.findall(r'UOP \((\w+), (\w+)\)',asm):
        assert uop_bgn in labels and uop_end in labels,(uop_bgn,uop_end)
        assert 0<=labels[uop_bgn]<=labels[uop_end]<=len(uops)
    # Check program emits exact tensor bytes when generated as files.
    with tempfile.TemporaryDirectory() as tmp:
        _,_,asm_path,out=ko.generate(Path(tmp),'testcase',h,w,th,tw,cin,cout,group,seed)
        assert asm_path.read_text()==ko.compact_assembly(asm)
        assert (out/'expected.bin').read_bytes()==expected.tobytes()
        assert (out/'pw_weights.bin').read_bytes()==compact['pw_weights.bin']
    return len(asm.splitlines()),base.instruction_count(asm),l.total_uops,profile


def main():
    print('Step 10: independent packed CPU and SRAM/STORE addressing checks')
    cases=[
        (2,4,2,2,64,32,16,2026),
        (2,4,2,2,64,32,32,2026),
        (4,4,2,2,64,64,16,2026),
        (4,4,2,2,64,64,32,2026),
        (4,4,2,2,64,64,64,2026),
        (4,6,2,3,32,64,32,31),
        (4,6,2,3,32,64,64,31),
        (14,14,7,7,512,512,256,2026),
        (14,14,7,7,512,512,128,2026),
    ]
    for i,c in enumerate(cases,1):
        _,ic,uops,profile=numerical_case(*c)
        print(f'PASS {i}/{len(cases)} H={c[0]} W={c[1]} C={c[4]} K={c[5]} Ko={c[6]}: '
              f'IC={ic}, UOP={uops}, DRAM={sum(profile[k] for k in ("inp_load_nbytes","wgt_load_nbytes","acc_load_nbytes","uop_load_nbytes","out_store_nbytes"))}')
    # Expected resource rejection: all 512 PW outputs together cannot
    # coexist with the DW weight SRAM at Cin=512.
    p=base.make_plan(14,14,7,7,512,512,'stream')
    try:
        ko.make_layout(p,512)
    except ValueError as exc:
        assert 'WGT SRAM' in str(exc)
    else:
        raise AssertionError('Ko=512 must fail SRAM bounds')
    print(f'PASS: {len(cases)} numerical and structural configurations, Ko=512 rejected')
    print('NOTE: Actual C++ VTA assembly/run validation is still required.')

if __name__=='__main__':
    main()
