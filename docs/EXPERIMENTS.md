# Reproducible VTA quantization experiments

This repository includes Python generators and tests for an experimental
INT8 depthwise separable convolution (3x3 depthwise and 1x1 pointwise)
on the extended VTA functional simulator.

## What the repository stores

- Source: C assembler/disassembler, experimental functional simulator,
  Python generators, test scripts and build/runner scripts.
- Small, measured result summaries: `Q_final_comparison.csv`,
  `Q_step10_compare.csv`, `Q_step11_fsim_comparison.json`, and
  `Q_os_tile_sweep.csv`.
- The `.asm` programs and case-specific input/weight/bias/output `.bin`
  files are **generated**, not committed.

The full comparison uses shape `14x14x512 -> 512`, spatial tile `7x7`,
random seed `2026`, and the same CPU/reference data for all cases.

## Prerequisites

From the repository root, initialize the TVM submodule and build:

```bash
git submodule update --init --recursive
./build.sh
```

The simulator is built automatically on demand by `run.sh`, or can be
built directly using `experimental/vta_diag/build_diag.sh`.

## Regenerate and run a ko-major example

```bash
python3 experiments/quantization/M19Q_ko_group_demo.py \
  --height 14 --width 14 --tile-h 7 --tile-w 7 \
  --cin 512 --cout 512 --ko 256 --pw-mode stream \
  --seed 2026 --case Q_ko_256

./run.sh \
  experimental/assembly/quantization/Q_ko_256.asm \
  experiments/quantization/Q_ko_256/config.json \
  --dry-run

./run.sh \
  experimental/assembly/quantization/Q_ko_256.asm \
  experiments/quantization/Q_ko_256/config.json
```

For the full set of configurations, see the Python generator options
(`--help`) and the tests under `experiments/quantization/`.

## Compare FSIM-measured traffic

Once the corresponding cases have been generated and run:

```bash
python3 experiments/quantization/analyze_vta_profiles.py \
  --cases BASE=Q_os_grouped_cb64 KO256=Q_ko_256 KO128=Q_ko_128 \
  --csv experiments/quantization/Q_step10_compare.csv
```

Expected verified values from the original experiment:

| Variant | DRAM payload (bytes) | Vector ALU ops | GEMM micro-ops |
| --- | ---: | ---: | ---: |
| Spatial-major, Cb64 | 1,325,448 | 62,720 | 257,152 |
| Ko-major, Ko256 | 706,376 | 94,080 | 313,600 |
| Ko-major, Ko128 | 1,037,096 | 156,800 | 426,496 |

All three produce the same 100,352-byte output as the CPU reference.

**Important:** profiler counts represent *logical bytes and operations*
in the functional simulator. They are **not** measured hardware cycles,
wall-clock execution time, energy consumption, or physical DRAM-bus
transactions.

## TVM scheduling model (TVM 0.18.0)

```bash
export PYTHONPATH="$PWD/3rdparty/tvm/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PWD/3rdparty/tvm/build:$PWD/build/diag${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python3 experiments/quantization/M19Q_tvm_schedule_experiment.py \
  --mode small \
  --output-dir experiments/quantization/Q_tvm_step11_small

python3 experiments/quantization/M19Q_tvm_schedule_experiment.py \
  --mode full --ko 256 --skip-llvm \
  --output-dir experiments/quantization/Q_tvm_step11_full
```

The TE/TIR model verifies loop ordering and small-case numerical
correctness with LLVM. It does **not** model the complete VTA memory
hierarchy or all affine quantization instructions; those are exercised
by the VTA assembly runner and functional simulator.
