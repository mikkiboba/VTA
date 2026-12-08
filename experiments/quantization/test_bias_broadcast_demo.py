#!/usr/bin/env python3
"""Static/dataflow tests for Step 7. Does not execute the VTA C++ simulator."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import re
import tempfile

import numpy as np
import M19Q_bias_broadcast_demo as demo
from compare_m19q_os import asm_traffic


def check_queues(code: str):
    """Symbolic FIFO tokens for Load / Compute / Store (not cycle-accurate)."""
    queues = {k: [] for k in ("LD", "EX", "ST")}
    pending = []
    previous = None
    for raw in code.splitlines():
        line = raw.strip()
        if line.startswith("POP("):
            assert not pending
            pending = [x.strip() for x in line[4:-1].split(",")]
        elif line.startswith("PUSH("):
            assert previous is not None
            previous[2].extend(x.strip() for x in line[5:-1].split(","))
        elif re.match(r"(?:LOAD|GEMM|ALU|ACC_TO_INP|STOR|FINISH)(?:\.|\(|$)", line):
            if line.startswith("LOAD("):
                core = "EX" if line.startswith(("LOAD(ACC[", "LOAD(UOP[")) else "LD"
            elif line.startswith("STOR("):
                core = "ST"
            else:
                core = "EX"
            previous = [line, tuple(pending), []]
            queues[core].append(previous)
            pending = []
    assert not pending
    pos = dict.fromkeys(queues, 0)
    tokens = Counter()
    while any(pos[k] < len(queues[k]) for k in queues):
        changed = False
        for k in ("EX", "LD", "ST"):
            if pos[k] >= len(queues[k]):
                continue
            _, pops, pushes = queues[k][pos[k]]
            if all(tokens[t] >= pops.count(t) for t in set(pops)):
                for t in pops:
                    tokens[t] -= 1
                for t in pushes:
                    tokens[t] += 1
                pos[k] += 1
                changed = True
        if not changed:
            raise AssertionError(f"deadlock in symbolic queue model: {pos}, {tokens}")
    assert all(v == 0 for v in tokens.values()), tokens


def check_init_uops(p, code, buffers):
    """Emulate exactly the UOP addresses + FACTORS of bias initialization.

    This is stricter than checking only the mathematical reference: every DW/PW
    destination and source ACC entry must be correct, disjoint, and in bounds.
    """
    dw_start, pw_start, end = demo.acc_layout(p)
    a = np.full((end, demo.base.B), 867_530, dtype=np.int64)
    bd = np.frombuffer(buffers["bias_dw.bin"], "<i4").reshape(p.gi, demo.base.B)
    bp = np.frombuffer(buffers["bias_pw.bin"], "<i4").reshape(p.go, demo.base.B)
    a[dw_start:pw_start] = bd
    a[pw_start:end] = bp

    # PW UOP array: (dst=npix+k, src=pw_start+k, wgt=0)
    for k in range(p.go):
        uop = f"{p.pixels + k}, {pw_start + k}, 0"
        assert re.search(r"^" + re.escape(uop) + r"$", code, re.M)
        for pixel in range(p.pixels):
            dst = p.pixels + k + pixel * p.go
            assert p.pixels <= dst < dw_start
            a[dst] = 0  # GEMM.RST
            a[dst] += a[pw_start + k]  # ALU.ADD SRC
    expected_pw = np.tile(bp, (p.pixels, 1))
    assert np.array_equal(a[p.pixels:dw_start], expected_pw)

    for g in range(p.gi):
        uop = f"0, {dw_start + g}, 0"
        assert re.search(r"^" + re.escape(uop) + r"$", code, re.M)
        for pixel in range(p.pixels):
            dst = pixel
            assert 0 <= dst < p.pixels
            a[dst] = 0
            a[dst] += a[dw_start + g]
        assert np.array_equal(a[:p.pixels], np.tile(bd[g], (p.pixels, 1)))

    assert np.array_equal(a[dw_start:pw_start], bd)
    assert np.array_equal(a[pw_start:end], bp)
    assert code.count("GEMM.RST(ACC[") == p.num_tiles * (2 + p.gi)
    assert code.count("ALU.ADD(DST[") == 2 * p.num_tiles * (1 + p.gi)
    assert code.count("LOAD(ACC[") == 2
    assert code.count("PUSH(EX->LD)") == code.count("POP(EX->LD)")
    assert code.count("PUSH(LD->EX)") == code.count("POP(LD->EX)")
    assert code.count("PUSH(EX->ST)") == code.count("POP(EX->ST)")
    assert code.count("PUSH(ST->EX)") == code.count("POP(ST->EX)")
    check_queues(code)


def check_labels_and_uop_ranges(p, code: str):
    """Check assembler MAX_LABELS and exact half-open DW UOP ranges."""
    labels = {}
    uop_index = 0
    for raw in code.splitlines():
        line = raw.strip()
        match = re.fullmatch(r"([A-Za-z_][A-Za-z_0-9]*):", line)
        if match:
            name = match.group(1)
            assert name not in labels, f"Duplicate label: {name}"
            labels[name] = uop_index
        elif re.fullmatch(r"\d+\s*,\s*\d+\s*,\s*\d+", line):
            uop_index += 1

    assert len(labels) <= 128, f"Exceeded assembler MAX_LABELS: {len(labels)}"
    assert uop_index == p.num_uops + p.gi + p.go

    for g in range(p.gi):
        start = f"init_dw{g}_begin"
        end = f"init_dw{g+1}_begin" if g + 1 < p.gi else "init_dw_end"
        assert labels[start] == p.num_uops + g
        assert labels[end] == labels[start] + 1
        assert code.count(f"UOP ({start}, {end})") == 2 * p.num_tiles

    assert labels["init_pw_begin"] == p.num_uops + p.gi
    assert labels["init_pw_end"] == p.num_uops + p.gi + p.go
    return len(labels)


def test_configuration(h, w, th, tw, ci, co, mode, seed, zx, zdw, zout):
    p = demo.base.make_plan(h, w, th, tw, ci, co, mode)
    original, expected = demo.base.tensors(p, seed, zx, zdw, zout, 3, 5)
    cpu = demo.base.simulate_packed(p, original, 3, 5, zdw, zout)
    assert np.array_equal(cpu, expected)
    compact = demo.compact_bias_buffers(p, original)
    assert len(compact["bias_dw.bin"]) == ci * 4
    assert len(compact["bias_pw.bin"]) == co * 4
    assert len(compact["expected.bin"]) == h * w * co
    code = demo.assembly(p, 3, 5, zdw, zout)
    config = demo.base.build_config(p, code)
    config["max_uops"] = p.num_uops + p.gi + p.go
    assert config["max_uops"] <= 8192
    assert config["max_instructions"] >= demo.base.instruction_count(code)
    check_init_uops(p, code, compact)
    check_labels_and_uop_ranges(p, code)
    return p, code, compact


def main():
    total = 0
    for h, w, th, tw, ci, co in (
        (1, 2, 1, 2, 32, 32),
        (2, 4, 2, 2, 64, 32),
        (4, 4, 2, 2, 64, 64),
        (4, 6, 2, 3, 64, 32),
    ):
        for mode in ("stream", "resident", "auto"):
            for seed, zx, zdw, zout in ((2026, 7, -5, 11), (123, -8, 13, -21), (999, 0, 0, 0)):
                test_configuration(h, w, th, tw, ci, co, mode, seed, zx, zdw, zout)
                total += 1
    p, code, compact = test_configuration(14, 14, 7, 7, 512, 512, "auto", 2026, 7, -5, 11)
    total += 1
    before = asm_traffic(demo.base.assembly(p, 3, 5, -5, 11))
    after = asm_traffic(code)
    assert before["dram_total"] == 2_123_528
    assert after["bytes"]["acc_dw_bias"] == 2_048
    assert after["bytes"]["acc_pw_bias"] == 2_048
    assert after["bytes"]["inp"] == before["bytes"]["inp"]
    assert after["bytes"]["pw_w"] == before["bytes"]["pw_w"]
    assert after["bytes"]["out"] == before["bytes"]["out"]
    assert after["instructions"] == 1_445
    assert after["dram_total"] == 1_325_064
    assert check_labels_and_uop_ranges(p, code) == 107
    assert len(compact["bias_dw.bin"]) + len(compact["bias_pw.bin"]) == 4_096
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        p2, asm, folder = demo.generate(root, "Q_bias_smoke", 2, 4, 2, 2, 64, 32)
        assert asm.is_file() and (folder/"config.json").is_file()
        assert json.loads((folder/"config.json").read_text())["max_uops"] == p2.num_uops+p2.gi+p2.go
    try:
        demo.acc_layout(p, acc_kib=100)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected insufficient ACC capacity")
    print(f"PASS: {total} packed-vs-CPU configurations, ACC broadcast UOP address checks")
    print("PASS: LD/EX/ST symbolic dependencies and program size / scratch bounds")
    print(f"Step 7: {after['dram_total']:,} payload bytes, {after['instructions']} instructions")
    print("NOTE: C++ VTA assembly/run validation must still be performed in Docker")


if __name__ == "__main__":
    main()
