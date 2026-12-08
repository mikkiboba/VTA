#!/usr/bin/env python3
"""Step-9 static + packed-memory regression tests (not VTA C++ execution)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import re
import tempfile

import numpy as np
import M19Q_spatial_tiling_compare as base
import M19Q_bias_broadcast_demo as bias
import M19Q_grouped_pw_demo as grouped
from compare_m19q_os import asm_traffic


def symbolic_tokens(code: str):
    """Verify three FIFO queues can drain: symbolic dependence, not cycles."""
    queues = {k: [] for k in ('LD','EX','ST')}
    pending=[]
    previous=None
    for raw in code.splitlines():
        line=raw.strip()
        if line.startswith('POP('):
            assert not pending
            pending=[s.strip() for s in line[4:-1].split(',')]
        elif line.startswith('PUSH('):
            assert previous is not None
            previous[2].extend(s.strip() for s in line[5:-1].split(','))
        elif re.match(r'(?:LOAD|GEMM|ALU|ACC_TO_INP|STOR|FINISH)(?:\.|\(|$)',line):
            if line.startswith('LOAD('):
                core='EX' if line.startswith(('LOAD(ACC[','LOAD(UOP[')) else 'LD'
            elif line.startswith('STOR('):
                core='ST'
            else:
                core='EX'
            previous=[line,tuple(pending),[]]
            queues[core].append(previous)
            pending=[]
    assert not pending
    pos={name:0 for name in queues}
    tokens=Counter()
    while any(pos[k]<len(queues[k]) for k in pos):
        progress=False
        for k in ('EX','LD','ST'):
            if pos[k]>=len(queues[k]):
                continue
            _,pops,pushes=queues[k][pos[k]]
            if all(tokens[t]>=pops.count(t) for t in set(pops)):
                for t in pops:tokens[t]-=1
                for t in pushes:tokens[t]+=1
                pos[k]+=1
                progress=True
        if not progress:
            raise AssertionError(f'queue deadlock at {pos}; tokens={tokens}')
    assert all(v==0 for v in tokens.values()),tokens


def check_pw_mapping(p, code: str, cb: int):
    n,uops_expected,dmas=grouped.validate_group(p,cb)
    labels,uops=grouped.uop_labels(code)
    assert len(labels)<=128
    assert len(uops)==uops_expected
    assert code.count(f'LOAD(UOP[0], MEM[@UOP_ADDR@, {uops_expected}])')==1
    assert code.count(f'LOAD(WGT[{p.dw_blocks}], MEM[')==dmas
    assert code.count('GEMM.DIAG(')==p.gi*p.num_tiles
    assert code.count('GEMM(ACC[')==p.gi*p.num_tiles
    assert code.count('STOR(')==p.num_tiles
    assert code.count('POP(LD->EX)')==code.count('PUSH(LD->EX)')
    assert code.count('POP(EX->LD)')==code.count('PUSH(EX->LD)')
    assert code.count('POP(ST->EX)')==code.count('PUSH(ST->EX)')
    assert code.count('POP(EX->ST)')==code.count('PUSH(EX->ST)')
    if n==1:
        return
    start_original=9*p.gi
    assert labels['pw_begin']==start_original
    assert labels['pw_end']==start_original+p.go
    old_uops=p.num_uops+p.gi+p.go
    assert labels['barrier_begin']==uops_expected
    assert labels['barrier_end']==uops_expected
    assert code.count(f'GEMM.RST(ACC[{uops_expected}:{uops_expected}])')==p.num_tiles
    for local in range(1,n):
        start=old_uops+(local-1)*p.go
        name=f'pw_chunk{local}_begin'
        assert labels[name]==start
        endname=f'pw_chunk{local+1}_begin' if local+1<n else 'barrier_begin'
        assert labels[endname]==start+p.go
        for k in range(p.go):
            # Note PW UOP source index must stay 0: ACC_TO_INP writes INP[0].
            assert uops[start+k]==(p.pixels+k,0,p.dw_blocks+local*p.go+k)

    chunks=[]
    lines=code.splitlines()
    for i,line in enumerate(lines):
        m=re.match(r'# c_block=(\d+) \(channels \d+\.\.\d+\)',line)
        if m:chunks.append((i,int(m.group(1))))
    assert len(chunks)==p.gi*p.num_tiles
    for i,(start,g) in enumerate(chunks):
        end=chunks[i+1][0] if i+1<len(chunks) else len(lines)
        body=lines[start:end]
        local=g % n
        group_len=min(n,p.gi-(g-local))
        pw_loads=[s for s in body if s.startswith(f'LOAD(WGT[{p.dw_blocks}], MEM[')]
        if local==0:
            assert pw_loads==[
                f'LOAD(WGT[{p.dw_blocks}], MEM[{base.symbol("PW_ADDR",g*p.go)}, '
                f'1, {group_len*p.go}, {group_len*p.go}])'
            ]
        else:
            assert not pw_loads
        pw_for=[s for s in body if re.match(r'FOR \(\d+, \d+\) UOP \(pw_(?:begin|chunk)',s)]
        assert len(pw_for)==1
        if local==0:
            assert 'UOP (pw_begin, pw_end)' in pw_for[0]
            u0=9*p.gi
        else:
            nextlabel=f'pw_chunk{local+1}_begin' if local+1<n else 'barrier_begin'
            assert f'UOP (pw_chunk{local}_begin, {nextlabel})' in pw_for[0]
            u0=old_uops+(local-1)*p.go
        assert f'GEMM(ACC[{u0}:{u0+p.go}], INP[{u0}:{u0+p.go}], WGT[{u0}:{u0+p.go}])' in body
        assert body.count('POP(LD->EX)')==1+(local==0)
        assert body.count('PUSH(LD->EX)')==1+(local==0)
    symbolic_tokens(code)


def expect_failure(fn, message):
    try:
        fn()
    except (ValueError, AssertionError) as e:
        assert message.lower() in str(e).lower(),str(e)
    else:
        raise AssertionError('Expected failure: '+message)


def one_case(h,w,th,tw,ci,co,cb,seed,zx,zdw,zout):
    p=base.make_plan(h,w,th,tw,ci,co,'stream')
    original, expected=base.tensors(p,seed,zx,zdw,zout,3,5)
    compact=bias.compact_bias_buffers(p,original)
    n=cb//16
    actual=grouped.simulate_grouped(p,n,compact,3,5,zdw,zout)
    assert np.array_equal(expected,actual)
    assert np.array_equal(expected,base.simulate_packed(p,original,3,5,zdw,zout))
    code=grouped.assembly(p,cb,3,5,zdw,zout)
    check_pw_mapping(p,code,cb)
    stats=asm_traffic(code)
    original_stats=asm_traffic(bias.assembly(p,3,5,zdw,zout))
    assert stats['bytes']['pw_w']==original_stats['bytes']['pw_w']
    assert stats['bytes']['inp']==original_stats['bytes']['inp']
    assert stats['bytes']['acc_dw_bias']==original_stats['bytes']['acc_dw_bias']
    assert stats['bytes']['acc_pw_bias']==original_stats['bytes']['acc_pw_bias']
    assert stats['bytes']['out']==original_stats['bytes']['out']
    extra_uops=(n-1)*p.go
    assert stats['dram_total']==original_stats['dram_total']+4*extra_uops
    pw_removed=p.num_tiles*(p.gi-(p.gi+n-1)//n)
    assert stats['instructions']==original_stats['instructions']-pw_removed
    assert stats['loads_stores']['pw_w']==p.num_tiles*((p.gi+n-1)//n)
    return p,code,expected,stats


def main():
    total=0
    for h,w,th,tw,ci,co in ((1,2,1,2,32,32),(2,4,2,2,64,32),
                            (4,4,2,2,80,48),(4,6,2,3,128,64)):
        for cb in (32,64):
            if cb>ci:continue
            for seed,zx,zdw,zout in ((2026,7,-5,11),(123,-8,13,-21),(999,0,0,0)):
                one_case(h,w,th,tw,ci,co,cb,seed,zx,zdw,zout)
                total+=1
    # Full-layer reference and exact predicted counters.
    full={}
    for cb,inst,uops,dmas,byte_total in ((16,1445,386,128,1325064),
                                          (32,1381,418,64,1325192),
                                          (64,1349,482,32,1325448),
                                          (128,1333,610,16,1325960),
                                          (256,1325,866,8,1326984)):
        p,code,expected,stats=one_case(14,14,7,7,512,512,cb,2026,7,-5,11)
        assert stats['instructions']==inst
        assert grouped.uop_labels(code)[0]['barrier_begin']==uops
        assert stats['loads_stores']['pw_w']==dmas
        assert stats['dram_total']==byte_total
        full[cb]=expected.tobytes()
        total+=1
    assert len(set(full.values()))==1
    p=base.make_plan(14,14,7,7,512,512,'stream')
    assert grouped.assembly(p,16,3,5,-5,11)==bias.assembly(p,3,5,-5,11)
    expect_failure(lambda:grouped.validate_group(p,17),'multiple of 16')
    expect_failure(lambda:grouped.validate_group(p,512),'WGT SRAM')
    expect_failure(lambda:grouped.assembly(p,384,3,5,-5,11),'MAX_LABELS')
    psmall=base.make_plan(2,4,2,2,64,32,'resident')
    expect_failure(lambda:grouped.validate_group(psmall,32),'stream')
    with tempfile.TemporaryDirectory() as td:
        p,asm,out=grouped.generate(Path(td),'Q_grp_test',2,4,2,2,64,32,32,pw_mode='stream')
        assert asm.is_file()
        assert json.loads((out/'config.json').read_text())['max_uops']==48
        assert (out/'expected.bin').stat().st_size==256
    print(f'PASS: {total} packed-vs-CPU configurations including 512->512')
    print('PASS: grouped WGT SRAM mapping, all PW UOP ranges, FIFO tokens')
    print('PASS: baseline equality, exact DRAM/LOAD/instruction counts, errors')
    print('NOTE: Actual C++ VTA assembly/FSIM execution still required')


if __name__=='__main__':
    main()
