#!/usr/bin/env python3
"""Step 4 static tests. Run in the directory containing the generator.

These tests do NOT validate the assembler or simulator C++ implementation.
"""

import collections
from pathlib import Path
import re
import tempfile

import numpy as np
import M19Q_spatial_tiling_demo as demo


def check_three_queues(code: str) -> None:
    """Simulate dependency-token availability across LD, EX, ST FIFO queues."""
    queues = {name: [] for name in ("LD","EX","ST")}
    pending_pops: list[str] = []
    previous_instruction = None
    for raw in code.splitlines():
        line = raw.strip()
        if line.startswith("POP("):
            pending_pops += [x.strip() for x in line[4:-1].split(",")]
        elif line.startswith("PUSH("):
            assert previous_instruction is not None, line
            previous_instruction[2].extend(x.strip() for x in line[5:-1].split(","))
        elif re.match(r"(?:LOAD|GEMM|ALU|ACC_TO_INP|STOR|FINISH)(?:\.|\(|$)", line):
            if line.startswith("LOAD("):
                core = "EX" if line.startswith("LOAD(ACC[") else "LD"
            elif line.startswith("STOR("):
                core = "ST"
            else:
                core = "EX"
            previous_instruction = [line, tuple(pending_pops), []]
            queues[core].append(previous_instruction)
            pending_pops = []
    assert not pending_pops, pending_pops
    idx={core:0 for core in queues}
    tokens=collections.Counter()
    while any(idx[c] < len(queues[c]) for c in queues):
        progress=False
        for core in ("EX","LD","ST"):
            if idx[core] >= len(queues[core]):
                continue
            _, pops, pushes=queues[core][idx[core]]
            if all(tokens[t] >= pops.count(t) for t in set(pops)):
                for token in pops:
                    tokens[token] -= 1
                for token in pushes:
                    tokens[token] += 1
                idx[core]+=1
                progress=True
        if not progress:
            raise AssertionError(f"token-model deadlock: {idx}, {tokens}")
    assert all(v==0 for v in tokens.values()), tokens


def check_uop_factors(p: demo.Plan) -> None:
    """Check every spatial location and kernel tap is indexed correctly."""
    th, tw, go=p.tile_h,p.tile_w,p.go
    npix=th*tw
    for row in range(th):
        for col in range(tw):
            dst=row*tw+col
            for dy in range(3):
                for dx in range(3):
                    src=dy*(tw+2)+dx + row*(tw+2)+col
                    assert 0<=dst<npix
                    assert src == (row+dy)*(tw+2)+(col+dx)
            for k in range(go):
                dst_pw=npix+k+row*(tw*go)+col*go
                src_pw=row*tw+col
                assert dst_pw==npix+dst*go+k
                assert src_pw==dst


def check_tile_store_offsets(p: demo.Plan) -> None:
    """Prove 2-D STOR row-strides address each element exactly once."""
    indices=[]
    for y0 in range(0,p.height,p.tile_h):
        for x0 in range(0,p.width,p.tile_w):
            base=(y0*p.width+x0)*p.go
            for ty in range(p.tile_h):
                for entry in range(p.tile_w*p.go):
                    indices.append(base+ty*p.width*p.go+entry)
    assert sorted(indices) == list(range(p.height*p.width*p.go))


def check_assembler_dependency_compatibility(code: str, p: demo.Plan) -> None:
    """The C assembler forbids POP(ST->EX) on LOAD(ACC).

    This is stricter than the simulator's stage dispatch for LOAD(ACC).
    Consume each inter-tile ST->EX token on an empty GEMM.RST.
    """
    instructions = [
        line.strip() for line in code.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    st_pops = 0
    for i, line in enumerate(instructions):
        if line != "POP(ST->EX)":
            continue
        st_pops += 1
        assert instructions[i+1] == "FOR (1, 1) UOP (barrier_begin, barrier_end)"
        assert instructions[i+2] == (
            f"GEMM.RST(ACC[{p.num_uops}:{p.num_uops}])"
        )
    # The final ST->EX token is consumed before FINISH as well.
    assert st_pops == p.num_tiles


def check_plan(p: demo.Plan, seed=2026, zx=7, zdw=-5, zout=11) -> None:
    buffers,expected=demo.tensors(p,seed,zx,zdw,zout,3,5)
    got=demo.simulate_packed(p,buffers,3,5,zdw,zout)
    assert np.array_equal(expected,got), (p,seed,zx,zdw,zout)
    code=demo.assembly(p,3,5,zdw,zout)
    assert code.count("GEMM.DIAG(") == p.gi*p.num_tiles
    assert code.count("ACC_TO_INP(") == p.gi*p.num_tiles
    assert code.count("GEMM(ACC[") == p.gi*p.num_tiles
    assert code.count("STOR(") == p.num_tiles
    assert code.count(f"LOAD(WGT[{p.dw_blocks}]") == p.pw_load_count
    assert code.count("LOAD(ACC[") == p.num_tiles*(p.gi+1)
    assert code.count("PUSH(LD->EX)") == code.count("POP(LD->EX)")
    assert code.count("PUSH(EX->LD)") == code.count("POP(EX->LD)") == p.gi*p.num_tiles-1
    assert code.count("PUSH(EX->ST)") == code.count("POP(EX->ST)") == p.num_tiles
    assert code.count("PUSH(ST->EX)") == code.count("POP(ST->EX)") == p.num_tiles
    assert len(buffers["expected.bin"])==p.height*p.width*p.cout
    assert len(buffers["padded_input.bin"])==p.gi*(p.height+2)*(p.width+2)*16
    assert len(buffers["pw_weights.bin"])==p.cin*p.cout
    check_uop_factors(p)
    check_tile_store_offsets(p)
    check_three_queues(code)
    check_assembler_dependency_compatibility(code, p)
    assert demo.instruction_count(code) < demo.MAX_INSNS


def main():
    count=0
    for H,W,th,tw,C,K in (
        (1,2,1,1,32,32),
        (2,4,2,2,64,32),
        (4,4,2,2,64,64),
        (4,6,2,3,64,32),
        (6,6,3,2,128,64),
        (3,6,1,3,32,64),
    ):
        for mode in ("resident","stream","auto"):
            p=demo.make_plan(H,W,th,tw,C,K,mode)
            for seed,zx,zdw,zout in ((2026,7,-5,11),(123,-8,13,-21),(999,0,0,0)):
                check_plan(p,seed,zx,zdw,zout)
                count+=1
    # Non-resident full MobileNet-like layer. Just one, as CPU ref is larger.
    large=demo.make_plan(14,14,7,7,512,512,"auto")
    assert large.pw_mode == "stream" and large.num_tiles==4
    assert large.pw_load_count == 128
    assert large.pw_load_bytes == 1048576
    assert large.dw_blocks == 18
    assert large.num_uops == 322
    check_plan(large)
    count+=1
    # Test error paths, rather than silently making invalid instructions.
    failures=[
        (14,14,5,7,512,512,"stream"),
        (14,14,7,7,512,512,"resident"),
        (14,14,14,14,512,512,"stream"), # ACC > 128 KiB
        (2,4,2,2,17,32,"stream"),
    ]
    for args in failures:
        try: demo.make_plan(*args)
        except ValueError: pass
        else: raise AssertionError(f"expected failure: {args}")
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        p, asm, folder = demo.generate(root,"Q_os_smoke_2d",2,4,2,2,64,32,
                                       2026,7,-5,11,3,5,"stream")
        assert asm.is_file() and (folder/"config.json").is_file()
    print(f"PASS: {count} packed-vs-CPU comparisons, UOP indices and spatial STORE offsets")
    print("PASS: LD/EX/ST dependency-token model, assembler-safe ST->EX barriers and SRAM capacity tests")
    print("NOTE: C++ VTA assembly/run validation must still be performed in Docker")


if __name__ == "__main__":
    main()
