# VTA Assembly Toolchain and ISA Extensions

A C assembler/disassembler and an extended functional simulator for the [Versatile Tensor Accelerator (VTA)](https://tvm.apache.org/), with experiments on depthwise separable convolutions and quantized INT8 inference.

The project builds on the VTA hardware specification included in Apache TVM. It provides an assembly-level workflow for generating, assembling, executing, and validating VTA programs. The extended simulator is intended for functional experiments; the results in this repository do **not** establish FPGA speedups or energy savings.

## Overview

The project has four main components:

1. **Assembler and disassembler:** a C static library that translates between textual VTA assembly and binary instructions/micro-operations (UOPs), including round-trip tests.
2. **ISA and simulator extensions:** experimental operations such as `GEMM.DIAG` for diagonal depthwise weights and `ACC_TO_INP` for transferring on-chip intermediates.
3. **Assembly execution tools:** a Python runner that allocates DRAM buffers from a JSON configuration, assembles instructions and runs the experimental functional simulator.
4. **Parametric workload generation:** a Python generator for quantized depthwise 3×3 + pointwise 1×1 convolution with automatic spatial tiling and pointwise weight chunking.

### Execution flow

```text
Input tensors + dimensions + quantization parameters
                    |
                    v
   Parametric generator (M19Q_data_gen.py)
                    |
       +------------+--------------+
       |                           |
   Assembly + UOPs             Binary buffers
       |                           |
       v                           |
    vtaAssemble()                   |
       |                           |
       +------------+--------------+
                    |
                    v
        Extended VTA functional simulator
                    |
                    v
          Output vs. CPU reference
```

## Repository structure

```text
.
├── 3rdparty/tvm/                   # Apache TVM submodule
├── include/vta.h                   # Public C library API
├── src/
│   ├── assembler.c
│   ├── disassembler.c
│   ├── vtaError.c
│   ├── tools/vta_run.py             # Assembly execution runner
│   ├── assembly/                    # Small standalone examples
│   └── tutorials/                   # C examples and experiments
├── experimental/
│   ├── vta_diag/                    # Extended VTA simulator and build script
│   └── assembly/                    # Research assembly programs and logs
│       ├── mobilenet-v1/
│       └── quantization/
├── experiments/
│   ├── quantization/
│   │   ├── M19Q_data_gen.py        # Final parametric generator
│   │   └── Q2_data_gen.py          # Fixed-shape regression generator
│   └── depthwise/
├── tests/test_runner.c             # Assembler/disassembler test suite
├── thesis/                         # Thesis work in progress
├── docs/EXPERIMENTS.md             # Experimental scope and results
├── build.sh
├── build_vta_tutorial.sh
└── run.sh
```

Some subdirectories shown above contain additional historical examples. Generated buffers and simulator binaries are not required in version control; the Python generators recreate them.

## Requirements

- Linux environment with GCC, CMake, Ninja, Python 3, and an LLVM toolchain (the current `build.sh` expects LLVM 14 at `/usr/bin/llvm-config-14`).
- NumPy for the quantized workload generators.
- Git with submodule support.
- Apache TVM's VTA functional simulator, built from the included submodule.

The supplied scripts have Linux-specific build assumptions. Adapt those paths before running on macOS or a different Linux toolchain.

## Clone and build

```bash
git clone --recurse-submodules https://github.com/mikkiboba/VTA.git
cd VTA
./build.sh
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

`build.sh` builds the VTA-dependent C library at `build/libvta.a`, compiles the test runner and runs its test suite. The `run.sh` script builds the experimental simulator and the shared assembler library when needed.

## Quick start: parametric quantized convolution

Generate a reproducible 28×28 input with 256 channels and 512 pointwise output channels:

```bash
python3 experiments/quantization/M19Q_data_gen.py \
  --height 28 --width 28 --cin 256 --cout 512 \
  --zx 7 --zdw -5 --zout 11 \
  --dw-shift 3 --pw-shift 5 \
  --seed 2026 --case Q3_28x28
```

This produces:

- `experimental/assembly/quantization/Q3_28x28.asm` — VTA assembly and UOP definitions.
- `experiments/quantization/Q3_28x28/config.json` — runner configuration.
- `experiments/quantization/Q3_28x28/*.bin` — input data, packed weights, corrected biases and CPU reference.

Assemble without executing:

```bash
./run.sh \
  experimental/assembly/quantization/Q3_28x28.asm \
  experiments/quantization/Q3_28x28/config.json \
  --dry-run
```

Execute and check the complete output against the CPU reference:

```bash
./run.sh \
  experimental/assembly/quantization/Q3_28x28.asm \
  experiments/quantization/Q3_28x28/config.json
```

The runner reports `PASS` only when the output matches the reference buffer. It also reports the dense GEMM and diagonal GEMM MAC counters.

### Use your own tensors

The generator accepts either all five input tensors or none (in which case it uses deterministic synthetic data):

| Option | Required tensor shape | Data type |
| --- | --- | --- |
| `--image` | `[height, width, cin]` | signed INT8 |
| `--dw` | `[3, 3, cin]` | signed INT8 |
| `--pw` | `[cout, cin]` | signed INT8 |
| `--dw-bias` | `[cin]` | signed INT32 |
| `--pw-bias` | `[cout]` | signed INT32 |

Both NumPy `.npy` files and raw `.bin` files are supported; raw INT32 bias values use little-endian encoding. Input zero-points and requantization shifts are controlled by `--zx`, `--zdw`, `--zout`, `--dw-shift`, and `--pw-shift`.

Example with user-provided files:

```bash
python3 experiments/quantization/M19Q_data_gen.py \
  --height 14 --width 14 --cin 512 --cout 512 \
  --image input.npy --dw dw.npy --pw pw.npy \
  --dw-bias dw_bias.npy --pw-bias pw_bias.npy \
  --zx 7 --zdw -5 --zout 11 \
  --dw-shift 3 --pw-shift 5 --case custom_case
```

## Supported workload and limitations

The current parametric generator supports:

- Batch size 1; input layout HWC.
- Depthwise convolution with a 3×3 kernel, stride 1 and same padding.
- Pointwise 1×1 convolution; channel counts that are positive multiples of 16.
- Signed INT8 activations and symmetric INT8 weights (`z_w = 0`), with INT32 biases and accumulators.
- Per-tensor requantization using right shifts (1–15), corrected biases, output zero-points and clipping to `[-128, 127]`.
- Automatic spatial tiling and pointwise weight chunks within the configured SRAM/UOP/instruction limits.

The generator intentionally rejects unsupported configurations, including those requiring extra channel decomposition or program subdivision. Padding is prepared on the host as a padded image; it does not materialize an `im2col` matrix. The quantization path is **not** a general calibrated quantization framework and does not support arbitrary real-valued scale factors.

The current tiling strategy favors correctness and on-chip intermediate reuse. In some cases, pointwise weights are reloaded for every spatial tile, increasing DRAM traffic. A verified functional result does not imply an optimal memory schedule or reduced runtime.

## ISA extensions and dataflow

The extended execution path can be summarized as:

```text
LOAD(UOP)
LOAD(WGT_DW)

for each spatial tile:
    LOAD(INP tile with halo)
    LOAD(corrected DW and PW biases into ACC)
    GEMM.DIAG
    ALU.SHR -> ALU.ADD -> ALU.MAX -> ALU.MIN   # DW requantization
    ACC_TO_INP                                   # on-chip intermediate

    for each pointwise weight chunk:
        LOAD(WGT_PW chunk)
        GEMM

    ALU.SHR -> ALU.ADD -> ALU.MAX -> ALU.MIN   # PW requantization
    STOR(output tile)

FINISH
```

Pipeline dependencies are represented by `PUSH` and `POP` instructions; they are omitted from this high-level sketch. The pointwise output accumulators remain in ACC until all weight chunks for the tile have been processed, so each spatial tile requires one final store.

## C library API

The public API is declared in [`include/vta.h`](include/vta.h):

```c
VTAErr vtaAssemble(
    const char *asmCode,
    VTAGenericInsn *insnBuffer, int maxInsn, int *numInsn,
    VTAUop *uopBuffer, int maxUop, int *numUop
);

VTAErr vtaDisassemble(
    const VTAGenericInsn *insnBuffer, int numInsn,
    const VTAUop *uopBuffer, int numUop,
    char *outBuffer, size_t outBufferSize
);

void vtaErrorPrint(VTAErr status, int lineNum);
```

The assembler supports loads/stores, labeled UOPs, `FOR` and `FACTORS`, GEMM/ALU operations and VTA pipeline dependencies. The disassembler produces assembly suitable for round-trip testing. The experimental ISA extensions must be used with the corresponding extended simulator, not assumed to be available in unmodified upstream VTA.

## Testing and experimental results

To run the C assembler/disassembler tests:

```bash
./build.sh
```

Verified functional simulator results include:

| Test | Input → output channels | Output bytes matched | Dense MACs | Diagonal MACs |
| --- | --- | ---: | ---: | ---: |
| Q2 | 14×14×512 → 512 | 100,352 | 51,380,224 | 903,168 |
| Q3 | 28×28×256 → 512 | 401,408 | 102,760,448 | 1,806,336 |
| Q3 | 14×14×1024 → 1024 | 200,704 | 205,520,896 | 1,806,336 |

These are **functional correctness** results against CPU references, not latency or power measurements. See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for interpretation and limitations.

## Thesis and research scope

This repository contains experimental software developed as part of a master's thesis in Computer Science. It studies extending VTA's assembly toolchain and simulator to support quantized depthwise separable convolutions under limited on-chip memory.

The code demonstrates the feasibility and correctness of the implemented execution path. It does not claim novel convolution algorithms, production-level model support, or measured hardware performance gains.
