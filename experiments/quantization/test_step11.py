#!/usr/bin/env python3
"""Pure-Python smoke tests for Step 11, requiring no installed TVM."""
import tempfile
import json
import sys
from pathlib import Path
import importlib.util
import numpy as np

root = Path(__file__).resolve().parent

def load(filename):
    spec = importlib.util.spec_from_file_location('module_' + filename.split('.')[0], root / filename)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m

s = load('M19Q_tvm_schedule_experiment.py')
c = load('M19Q_step11_compare.py')
r = s.describe(14, 14, 512, 512, 7, 7, 256)
assert r['dw_macs_spatial_major'] == 903168
assert r['dw_macs_ko_major'] == 1806336
assert r['pw_macs_either'] == 51380224
try:
    s.describe(14, 14, 512, 512, 7, 7, 300)
except ValueError:
    pass
else:
    raise AssertionError('Nondivisible Ko not rejected')

rng = np.random.default_rng(2026)
a = rng.integers(-3,4,(4,4,16),dtype=np.int8)
dw = rng.integers(-3,4,(3,3,16),dtype=np.int8)
pw = rng.integers(-3,4,(16,32),dtype=np.int8)
ref = s.expected_result(a,dw,pw)
assert ref.shape == (2,2,32)
assert ref.dtype == np.int32

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    prof = {x: 1 for x in c.TRAFFIC_KEYS}
    prof.update(alu_counter=2,gemm_counter=3)
    for name in c.CASES.values():
        case = root / name
        case.mkdir()
        (case / 'vta_profile.json').write_text(json.dumps(prof))
        (case / 'expected.bin').write_bytes(b'correct')
        (case / 'output.bin').write_bytes(b'correct')
    for name in c.CASES.values():
        b, d = c.load_case(root, name)
        assert b == b'correct' and d['total_DRAM_bytes'] == 5
    (root / 'Q_ko_256' / 'output.bin').write_bytes(b'bad')
    try:
        c.load_case(root, 'Q_ko_256')
    except ValueError:
        pass
    else:
        raise AssertionError('Corrupted output was not rejected')
print('PASS: analytic DW/PW counts, Ko constraints, NumPy reference shape')
print('PASS: FSIM profile parsing and corrupted output detection')
print('NOTE: actual TE lowering/LLVM execution requires the user Docker with TVM installed')
