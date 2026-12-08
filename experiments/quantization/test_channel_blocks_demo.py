#!/usr/bin/env python3
"""Run before attempting assembly in the VTA Docker container."""

from pathlib import Path
import tempfile
import collections
import re

import numpy as np

import M19Q_channel_blocks_demo as demo


def check_token_schedule(code: str) -> None:
    """Symbolic three-queue scheduler; not a substitute for C++ VTA execution."""
    queues = {name: [] for name in ("LD", "EX", "ST")}
    pending_pops = []
    previous_instruction = None
    for raw in code.splitlines():
        line = raw.strip()
        if line.startswith("POP("):
            pending_pops += line[4:-1].split(", ")
        elif line.startswith("PUSH("):
            assert previous_instruction is not None
            previous_instruction[2].extend(line[5:-1].split(", "))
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
    assert not pending_pops
    indices = {core: 0 for core in queues}
    tokens = collections.Counter()
    while any(indices[c] < len(queues[c]) for c in queues):
        progress = False
        for core in ("EX", "LD", "ST"):
            if indices[core] >= len(queues[core]):
                continue
            _, pops, pushes = queues[core][indices[core]]
            if all(tokens[p] > 0 for p in pops):
                for token in pops:
                    tokens[token] -= 1
                for token in pushes:
                    tokens[token] += 1
                indices[core] += 1
                progress = True
        if not progress:
            raise AssertionError(f"token-model deadlock: {indices}, {tokens}")
    assert all(value == 0 for value in tokens.values()), tokens


def test_packing_and_reduction() -> int:
    n = 0
    for cin, cout in ((32,32),(48,32),(64,32),(64,64),(128,128),(512,512)):
        for mode in ("stream", "auto"):
            for width in (1, 2, 4):
                p = demo.make_plan(width,cin,cout,mode)
                for seed, zx, zdw, zout in ((2026,7,-5,11),(123,-8,13,-21),(999,0,0,0)):
                    b, expected = demo.tensors(p,seed,zx,zdw,zout,3,5)
                    got = demo.simulate_packed(p,b,3,5,zdw,zout)
                    assert np.array_equal(expected,got), (cin,cout,mode,width,seed)
                    code = demo.assembly(p,3,5,zdw,zout)
                    assert code.count("GEMM.DIAG(") == p.gi
                    assert code.count("ACC_TO_INP(") == p.gi
                    assert code.count("GEMM(ACC[") == p.gi
                    assert code.count("STOR(") == 1
                    assert code.count(f"LOAD(WGT[{p.dw_blocks}]") == p.pw_load_count
                    # Explicit inter-core token count, including weights in stream mode.
                    assert code.count("PUSH(LD->EX)") == code.count("POP(LD->EX)")
                    assert code.count("PUSH(EX->LD)") == code.count("POP(EX->LD)") == p.gi-1
                    assert code.count("PUSH(EX->ST)") == code.count("POP(EX->ST)") == 1
                    assert code.count("PUSH(ST->EX)") == code.count("POP(ST->EX)") == 1
                    check_token_schedule(code)
                    assert len(b["pw_weights.bin"]) == cin * cout
                    assert len(b["expected.bin"]) == width * cout
                    assert p.dw_blocks + (p.gi*p.go if p.pw_mode=="resident" else p.go) <= p.wgt_capacity
                    n += 1
    return n


def test_rejections() -> None:
    try:
        demo.make_plan(2,512,512,"resident")
    except ValueError:
        pass
    else:
        raise AssertionError("resident must reject 512x512 at 256KiB WGT")
    for params in ((0,32,32), (17,32,32), (2,33,32), (2,32,33)):
        try: demo.make_plan(*params)
        except ValueError: pass
        else: raise AssertionError(f"must reject {params}")


def test_generation() -> None:
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        p, asm, folder = demo.generate(root,"Q_os_smoke",2,512,512,2026,7,-5,11,3,5,"auto")
        assert p.pw_mode == "stream"
        assert asm.is_file() and (folder/"config.json").is_file()
        assert (folder/"expected.bin").stat().st_size == 1024
        assert (folder/"pw_weights.bin").stat().st_size == 262144
        assert p.pw_load_count == 32
        assert p.pw_load_bytes == 262144


if __name__ == "__main__":
    n = test_packing_and_reduction()
    test_rejections()
    test_generation()
    print(f"PASS: {n} packed/CPU comparisons, UOP, LOAD/STORE and three-queue token checks")
    print("PASS: generation for 512->512 and SRAM capacity rejection for resident mode")
    print("NOTE: hardware assembly and C++ VTA functional execution still need to be run")
