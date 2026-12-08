#!/usr/bin/env python3
"""Step 11: compare prior *measured* VTA FSIM profiles and identical outputs.

Run from the root of the user repository; does NOT need a TVM Python import.
"""
import argparse
import json
from pathlib import Path

BASE = Path('experiments/quantization')
CASES = {
    'M19Q': 'Q_cmp_m19q',
    'SPATIAL_CB64': 'Q_os_grouped_cb64',
    'KO256': 'Q_ko_256',
    'KO128': 'Q_ko_128',
}
TRAFFIC_KEYS = ('inp_load_nbytes', 'wgt_load_nbytes', 'acc_load_nbytes',
                'uop_load_nbytes', 'out_store_nbytes')


def load_case(root, folder):
    p = root / folder
    prof = json.loads((p / 'vta_profile.json').read_text(encoding='utf-8'))
    binary = (p / 'output.bin').read_bytes()
    expected = (p / 'expected.bin').read_bytes()
    if binary != expected:
        raise ValueError(f'Expected output mismatch in {folder}')
    if not all(key in prof for key in TRAFFIC_KEYS):
        raise ValueError(f'Missing profiler traffic fields for {folder}')
    result = {
        'total_DRAM_bytes': sum(int(prof[key]) for key in TRAFFIC_KEYS),
        'ALU_vector_ops': int(prof['alu_counter']),
        'GEMM_microops': int(prof['gemm_counter']),
        'output_bytes': len(binary),
    }
    result.update({k: int(prof[k]) for k in TRAFFIC_KEYS})
    return binary, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=BASE)
    p.add_argument('--out', type=Path, default=BASE / 'Q_step11_fsim_comparison.json')
    args = p.parse_args()
    records = {}
    baseline_output = None
    for name, folder in CASES.items():
        binary, rec = load_case(args.root, folder)
        if baseline_output is None:
            baseline_output = binary
        elif binary != baseline_output:
            raise ValueError(f'Output differs across cases: {name}')
        records[name] = rec
    base_bytes = records['M19Q']['total_DRAM_bytes']
    print('FSIM-measured payload, NOT latency or measured cycles')
    for name, rec in records.items():
        rec['saved_vs_M19Q_pct'] = round(100.0 * (1 - rec['total_DRAM_bytes'] / base_bytes), 4)
        print(f"{name:15} {rec['total_DRAM_bytes']:>12,} B  "
              f"saved {rec['saved_vs_M19Q_pct']:>6.2f}%  "
              f"ALU={rec['ALU_vector_ops']:>7,}  GEMM_UOP={rec['GEMM_microops']:>7,}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        'note': 'Simulator functional counters, not cycle-accurate performance data',
        'all_equal_to_CPU_reference': True,
        'records': records,
    }, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(f'PASS: {len(records)} VTA output files equal their CPU reference and one another ({len(baseline_output):,} bytes)')
    print('Report:', args.out)

if __name__ == '__main__':
    main()
