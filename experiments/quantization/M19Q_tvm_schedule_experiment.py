#!/usr/bin/env python3
"""Step 11: inspect two DW -> PW TE loop schedules on the project's TVM.

This is NOT a VTA ISA generator or a hardware performance benchmark.
The teaching kernel uses int32 DW and PW reductions without the affine
requantization, per-channel zero points, barriers, or VTA-specific tiling.
The two generated schedules compute the same simplified function.

Usage:
  python3 M19Q_tvm_schedule_experiment.py --mode small --output-dir ...
  python3 M19Q_tvm_schedule_experiment.py --mode full --output-dir ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def describe(h: int, w: int, c: int, k: int, th: int, tw: int, ko: int):
    if min(h, w, c, k, th, tw, ko) <= 0:
        raise ValueError('All dimensions and tile sizes must be positive')
    if h % th or w % tw or k % ko:
        raise ValueError('H, W and K must be divisible by Th, Tw and Ko')
    ng = k // ko
    nt = h // th * (w // tw)
    return {
        'shape': f'{h}x{w}x{c}->{k}', 'tile': f'{th}x{tw}', 'Ko': ko,
        'ko_groups': ng, 'spatial_tiles': nt,
        # Arithmetic counts for the simplified, unfused conceptual nesting:
        'dw_macs_spatial_major': 9 * h * w * c,
        'dw_macs_ko_major': 9 * h * w * c * ng,
        'pw_macs_either': h * w * c * k,
        'caveat': ('Analytical loop-body work only; NOT VTA profiler numbers, '
                   'DMA estimates, or measured hardware cycles.'),
    }


def make_schedule(te, name, h, w, c, k, th, tw, ko):
    # Explicit, zero-padded input. The DW result is consumed by PW.
    a = te.placeholder((h + 2, w + 2, c), name='InputPadded', dtype='int8')
    dw_w = te.placeholder((3, 3, c), name='DWWeights', dtype='int8')
    pw_w = te.placeholder((c, k), name='PWWeights', dtype='int8')
    ry = te.reduce_axis((0, 3), 'ry')
    rx = te.reduce_axis((0, 3), 'rx')
    dw = te.compute(
        (h, w, c),
        lambda y, x, ci: te.sum(
            a[y + ry, x + rx, ci].astype('int32')
            * dw_w[ry, rx, ci].astype('int32'),
            axis=[ry, rx],
        ), name='Depthwise',
    )
    rc = te.reduce_axis((0, c), 'rc')
    pw = te.compute(
        (h, w, k),
        lambda y, x, ko_idx: te.sum(
            dw[y, x, rc] * pw_w[rc, ko_idx].astype('int32'),
            axis=rc,
        ), name='Pointwise',
    )
    s = te.create_schedule(pw.op)
    y, x, kout = s[pw].op.axis
    yo, yi = s[pw].split(y, factor=th)
    xo, xi = s[pw].split(x, factor=tw)
    ko_outer, ki = s[pw].split(kout, factor=ko)
    # Leave reduction axis innermost so the PW reduction stays intact.
    red = s[pw].op.reduce_axis[0]
    if name == 'spatial_major':
        s[pw].reorder(yo, xo, ko_outer, yi, xi, ki, red)
    elif name == 'ko_major':
        s[pw].reorder(ko_outer, yo, xo, yi, xi, ki, red)
    else:
        raise ValueError(f'Unsupported schedule: {name}')
    # DW is computed at the spatial-tile width outer loop. In spatial-major,
    # this attachment point is OUTSIDE ko_outer and hence reused over Ko;
    # in ko-major, it is INSIDE ko_outer and hence recomputed per Ko group.
    s[dw].compute_at(s[pw], xo)
    return s, [a, dw_w, pw_w, pw]


def expected_result(a, dw_w, pw_w):
    import numpy as np
    h = a.shape[0] - 2
    w = a.shape[1] - 2
    c = a.shape[2]
    dw = np.zeros((h, w, c), dtype=np.int32)
    for ky in range(3):
        for kx in range(3):
            dw += a[ky: ky + h, kx: kx + w, :].astype(np.int32) * \
                dw_w[ky, kx, :].astype(np.int32)
    return np.einsum('hwc,ck->hwk', dw, pw_w.astype(np.int32), optimize=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['small', 'full'], default='small')
    p.add_argument('--output-dir', type=Path, default=Path('experiments/quantization/Q_tvm_step11'))
    p.add_argument('--skip-llvm', action='store_true', help='Only inspect the lowered IR; do not build/run on CPU')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--ko', type=int, default=None, help='Override output-channel group size')
    args = p.parse_args()

    if args.mode == 'small':
        h, w, c, k, th, tw, ko = 4, 4, 32, 32, 2, 2, 16
    else:
        h, w, c, k, th, tw, ko = 14, 14, 512, 512, 7, 7, 256
    if args.ko is not None:
        ko = args.ko
    # Validate arguments before even trying to import TVM.
    describe(h, w, c, k, th, tw, ko)

    # Import TVM only here, so --help and the pure-Python test work without it.
    try:
        import tvm
        from tvm import te
    except (ImportError, OSError) as exc:
        raise SystemExit('Cannot import the TVM Python package from the project. '
                         'Set PYTHONPATH=3rdparty/tvm/python and LD_LIBRARY_PATH='
                         '3rdparty/tvm/build before running. Original error: ' + str(exc)) from exc

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    report = describe(h, w, c, k, th, tw, ko)
    report['tvm_version'] = str(getattr(tvm, '__version__', 'unknown'))
    report['tvm_python_path'] = str(getattr(tvm, '__file__', 'unknown'))
    report['model'] = ('TE integer DW(3x3) -> PW(1x1), no intermediate affine '
                       'requantization, biases, or explicit VTA SRAM/DMA')
    report['schedules'] = {}

    for name in ('spatial_major', 'ko_major'):
        s, tensors = make_schedule(te, name, h, w, c, k, th, tw, ko)
        text = str(tvm.lower(s, tensors, simple_mode=True))
        path = out / (name + '_lowered_tir.txt')
        path.write_text(text + '\n', encoding='utf-8')
        if 'Depthwise' not in text or 'Pointwise' not in text:
            raise AssertionError('Lowered TIR is missing DW/PW stages')
        report['schedules'][name] = {'lowered_tir_path': str(path)}
        print(f'{name}: lowered TIR -> {path}')

    run_llvm = not args.skip_llvm
    if args.mode == 'full' and run_llvm:
        # Full shape is useful for IR inspection, not CPU execution here.
        print('Full shape: skipping LLVM execution (use --mode small for CPU checks)')
        run_llvm = False
    if run_llvm:
        try:
            llvm_available = bool(tvm.runtime.enabled('llvm'))
        except AttributeError:
            llvm_available = False
        if not llvm_available:
            print('LLVM target is not enabled in this TVM build: skipping CPU checks.')
            report['llvm_check'] = 'SKIPPED: backend not enabled'
        else:
            import numpy as np
            rng = np.random.default_rng(args.seed)
            in_np = rng.integers(-3, 4, size=(h + 2, w + 2, c), dtype=np.int8)
            dw_np = rng.integers(-3, 4, size=(3, 3, c), dtype=np.int8)
            pw_np = rng.integers(-3, 4, size=(c, k), dtype=np.int8)
            ref = expected_result(in_np, dw_np, pw_np)
            device = tvm.cpu(0)
            for name in ('spatial_major', 'ko_major'):
                sch, tensors = make_schedule(te, name, h, w, c, k, th, tw, ko)
                f = tvm.build(sch, tensors, target='llvm', name='step11_' + name)
                a_tvm = tvm.nd.array(in_np, device=device)
                dw_tvm = tvm.nd.array(dw_np, device=device)
                pw_tvm = tvm.nd.array(pw_np, device=device)
                out_tvm = tvm.nd.empty((h, w, k), dtype='int32', device=device)
                f(a_tvm, dw_tvm, pw_tvm, out_tvm)
                np.testing.assert_array_equal(out_tvm.numpy(), ref)
                print(f'PASS: {name} LLVM output equals independent NumPy reference ({ref.nbytes} bytes)')
            report['llvm_check'] = 'PASS: both scheduled kernels equal the same NumPy reference'
    else:
        report['llvm_check'] = 'SKIPPED: IR-only or full shape'

    path = out / 'step11_tvm_report.json'
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('TVM version:', report['tvm_version'])
    print('DW MACs (conceptual): spatial=', report['dw_macs_spatial_major'],
          'ko=', report['dw_macs_ko_major'])
    print('PW MACs (conceptual):', report['pw_macs_either'])
    print('PASS: IR generation for both schedules')
    print('Report:', path)

if __name__ == '__main__':
    main()
