#!/usr/bin/env python3
"""Isolated tests for compare_m19q_os.py; no VTA .so required."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
COMPARATOR = HERE / "compare_m19q_os.py"


def run(cmd, ok=True):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if ok and p.returncode:
        raise AssertionError(f"Command failed:\n{p.stdout}\n{p.stderr}")
    if not ok and p.returncode == 0:
        raise AssertionError("Expected failure, got success")
    return p


def test_traffic():
    spec = importlib.util.spec_from_file_location("m19q_comparator_test", COMPARATOR)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    source = """\
LOAD(UOP[0], MEM[@UOP_ADDR@, 10])
LOAD(INP[0], MEM[@INP_ADDR@, 3, 5, 10])
LOAD(WGT[3], MEM[@PW_ADDR@, 1, 2, 2])
LOAD(ACC[0], MEM[@BPW_ADDR@, 1, 4, 4])
STOR(MEM[@OUT_ADDR@, 2, 4, 8], ACC[4])
FINISH
"""
    stat = mod.asm_traffic(source)
    assert stat["bytes"] == {
        "uop": 40, "inp": 3*5*16, "dw_w": 0, "pw_w": 2*256,
        "acc_dw_bias": 0, "acc_pw_bias": 4*64, "acc_other": 0, "out": 2*4*16
    }
    assert stat["instructions"] == 6


def test_prepare_check():
    with tempfile.TemporaryDirectory() as td:
        fake = Path(td)
        q = fake / "experiments/quantization"
        h = fake / "experimental/vta_diag/vta-hw/config"
        q.mkdir(parents=True)
        h.mkdir(parents=True)
        (fake / "run.sh").write_text("#!/bin/sh\n")
        (h / "vta_config.py").write_text(
            "print('-DVTA_LOG_BATCH=0 -DVTA_LOG_BLOCK_IN=4 -DVTA_LOG_BLOCK_OUT=4 "
            "-DVTA_LOG_INP_WIDTH=3 -DVTA_LOG_WGT_WIDTH=3 -DVTA_LOG_OUT_WIDTH=3 "
            "-DVTA_LOG_ACC_WIDTH=5 -DVTA_LOG_INP_BUFF_SIZE=15 -DVTA_LOG_WGT_BUFF_SIZE=18 "
            "-DVTA_LOG_ACC_BUFF_SIZE=17 -DVTA_LOG_UOP_BUFF_SIZE=15')\n"
        )
        shutil.copy2(HERE / "M19Q_spatial_tiling_compare.py", q)
        choices = [ROOT / "experiments/quantization/M19Q_allInSRAM_data_gen.py",
                   ROOT / "experiments/quantization/M19Q_data_gen.py"]
        baseline = next((p for p in choices if p.exists()), None)
        if baseline is None:
            raise AssertionError("Need baseline M19Q generator to test")
        shutil.copy2(baseline, q / "M19Q_data_gen.py")
        cmd = [sys.executable, str(COMPARATOR), "prepare", "--root", str(fake),
               "--height", "2", "--width", "4", "--cin", "64", "--cout", "32",
               "--tile-h", "2", "--tile-w", "2", "--pw-mode", "stream"]
        prep = run(cmd)
        assert "SHARED TENSORS" in prep.stdout
        assert "REFERENCE" in prep.stdout
        case_a, case_b = q / "Q_cmp_m19q", q / "Q_cmp_os"
        expected = (case_a / "expected.bin").read_bytes()
        assert len(expected) == 256
        assert expected == (case_b / "expected.bin").read_bytes()
        check = cmd.copy()
        check[2] = "check"
        run(check, ok=False)  # .so simulator not executed yet
        (case_a / "output.bin").write_bytes(expected)
        (case_b / "output.bin").write_bytes(expected)
        out = run(check)
        assert "PASS: M19Q and output-stationary simulator outputs are identical" in out.stdout
        (case_b / "output.bin").write_bytes(b"!" + expected[1:])
        run(check, ok=False)
        print("PASS: compare prepare/check, missing/stale/corrupt output detection")


if __name__ == "__main__":
    test_traffic()
    print("PASS: assembly payload parser")
    test_prepare_check()
