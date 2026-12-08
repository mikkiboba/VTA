#!/usr/bin/env python3
"""Q2: full M19 14x14x512, no im2col, affine INT8 requantization.

The inference model is deliberately small and fully specified:
* signed INT8 activations with nonzero zero-points
* symmetric signed INT8 weights (zero-point = 0)
* INT32 per-channel biases with offline zero-point correction
* multiplier constrained to power-of-two (arithmetic right shift)
* round ties toward +infinity, clamp to [-128,127]

No new simulator opcode is required. The CPU reference computes from
centered activations and original biases, independently of corrected bias.
"""
from asm_syntax import compact_assembly

import json
import random
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "experiments/quantization/Q2_m19_full"
ASM = ROOT / "experimental/assembly/quantization/Q2_m19_full.asm"

SIDE = 14
PADDED_SIDE = SIDE + 2
CHANNELS = 512
BLOCK = 16
GROUPS = CHANNELS // BLOCK
TAPS = 9
OUT_GROUPS_HALF = GROUPS // 2
PIXELS_PER_TILE = SIDE

DW_ACC_BLOCKS = SIDE * GROUPS    # 448 ACC blocks
PW_ACC_BASE = DW_ACC_BLOCKS     # PW occupies ACC[448:896]
ACC_BLOCKS_TOTAL = 2 * DW_ACC_BLOCKS
DW_UOP_BEGIN = 1
DW_UOP_END = DW_UOP_BEGIN + GROUPS * TAPS        # 289
PW0_UOP_BEGIN = DW_UOP_END                       # 289
PW0_UOP_END = PW0_UOP_BEGIN + OUT_GROUPS_HALF * GROUPS   # 801
PW1_UOP_BEGIN = PW0_UOP_END                       # 801
PW1_UOP_END = PW1_UOP_BEGIN + OUT_GROUPS_HALF * GROUPS   # 1313
QDW_UOP_BEGIN, QDW_UOP_END = PW1_UOP_END, PW1_UOP_END + 1
QPW_UOP_BEGIN, QPW_UOP_END = QDW_UOP_END, QDW_UOP_END + 1
UOP_COUNT = QPW_UOP_END                          # 1315

Z_X = 7        # input signed INT8 zero-point
Z_DW = -5      # depthwise output / pointwise input zero-point
Z_OUT = 11     # pointwise output zero-point
DW_SHIFT = 3   # DW output scale ratio 1/8
PW_SHIFT = 5   # PW output scale ratio 1/32
DW_ROUND = 1 << (DW_SHIFT - 1)
PW_ROUND = 1 << (PW_SHIFT - 1)


def clamp_i8(x: int) -> int:
    return min(127, max(-128, x))


def write_i8(path: Path, data: list[int]) -> None:
    path.write_bytes(bytes(v & 0xFF for v in data))


def alu_asm(label: str, begin: int, end: int, count: int, shift: int, z_out: int) -> list[str]:
    """Four ALU instructions, using one UOP and an outer block-index factor."""
    operations = [
        ("SHR", shift),
        ("ADD", z_out),
        ("MAX", -128),
        ("MIN", 127),
    ]
    return [s for opname, imm in operations for s in (
        f"FOR ({count}, 1) UOP ({label}_begin, {label}_end) FACTORS(1, 0, 0, 0)",
        f"ALU.{opname}(DST[{begin}:{end}], {imm})",
    )]


def make_asm() -> str:
    lines = [
        "# Q2: 14x14x512 full depthwise separable, affine INT8 inference",
        "# Integer-only fixed power-of-two scaling and saturating conversion",
        "# Input padded with Z_X (NOT numerical zero); no im2col",
        "rst_begin:", "0, 0, 0", "rst_end:", "",
        "dw_begin:",
    ]
    for group in range(GROUPS):
        for dy in range(3):
            for dx in range(3):
                tap = dy * 3 + dx
                src = (dy * PADDED_SIDE + dx) * GROUPS + group
                wgt = group * TAPS + tap
                lines.append(f"{group}, {src}, {wgt}")

    lines += ["dw_end:", "", "pw0_begin:"]
    for out_group in range(OUT_GROUPS_HALF):
        for group in range(GROUPS):
            dst = PW_ACC_BASE + out_group
            wgt = 18 + out_group * GROUPS + group
            lines.append(f"{dst}, {group}, {wgt}")

    lines += ["pw0_end:", "", "pw1_begin:"]
    for out_group in range(OUT_GROUPS_HALF):
        for group in range(GROUPS):
            dst = PW_ACC_BASE + OUT_GROUPS_HALF + out_group
            wgt = 18 + out_group * GROUPS + group
            lines.append(f"{dst}, {group}, {wgt}")

    lines += [
        "pw1_end:", "",
        "qdw_begin:", "0, 0, 0", "qdw_end:", "",
        "qpw_begin:", f"{PW_ACC_BASE}, 0, 0", "qpw_end:", "",
        "barrier_begin:", "barrier_end:", "",
        f"LOAD(UOP[0], MEM[@UOP_ADDR@, {UOP_COUNT}])",
        "LOAD(WGT[0], MEM[@WGT0_ADDR@, 1, 530, 530])",
        "",
    ]

    for y in range(SIDE):
        lines += [f"# ===== Output row {y} ====="]
        if y != 0:
            # EX->LD token generated after quantizing the preceding PW row.
            lines += [
                "POP(EX->LD)",
                "LOAD(WGT[18], MEM[@WGT0_ADDR+18@, 1, 512, 512])",
            ]

        dram_offset = y * PADDED_SIDE * GROUPS
        base = f"@INP_ADDR+{dram_offset}@" if dram_offset else "@INP_ADDR@"
        lines += [
            f"LOAD(INP[0], MEM[{base}, 3, {PADDED_SIDE * GROUPS}, {PADDED_SIDE * GROUPS}])",
            "PUSH(LD->EX)",
            "",
            # Before overwriting ACC with the next row's biases, wait for the
            # preceding STORE. The empty-UOP GEMM.RST is a synchronization barrier.
            "POP(LD->EX)" if y == 0 else "POP(LD->EX, ST->EX)",
            "FOR (1, 1) UOP (barrier_begin, barrier_end)",
            f"GEMM.RST(ACC[{UOP_COUNT}:{UOP_COUNT}])",
            # LOAD(ACC) is executed on the EX core (per sim_tlpp.cc).
            f"LOAD(ACC[0], MEM[@BIAS_ADDR@, 1, {ACC_BLOCKS_TOTAL}, {ACC_BLOCKS_TOTAL}])",
            "",
            # 14 spatial positions, 32 channel groups, 9 taps/channel.
            f"FOR ({PIXELS_PER_TILE}, 1) UOP (dw_begin, dw_end) FACTORS(32, 0, 32, 0, 0, 0)",
            f"GEMM.DIAG(ACC[{DW_UOP_BEGIN}:{DW_UOP_END}], INP[{DW_UOP_BEGIN}:{DW_UOP_END}], WGT[{DW_UOP_BEGIN}:{DW_UOP_END}])",
            # Requantize the DW result IN ACC before converting it to INP INT8.
            *alu_asm("qdw", QDW_UOP_BEGIN, QDW_UOP_END, DW_ACC_BLOCKS, DW_SHIFT, Z_DW),
            f"ACC_TO_INP(INP[0], ACC[0], {DW_ACC_BLOCKS})",
            "",
            f"FOR ({PIXELS_PER_TILE}, 1) UOP (pw0_begin, pw0_end) FACTORS(32, 0, 32, 0, 0, 0)",
            f"GEMM(ACC[{PW0_UOP_BEGIN}:{PW0_UOP_END}], INP[{PW0_UOP_BEGIN}:{PW0_UOP_END}], WGT[{PW0_UOP_BEGIN}:{PW0_UOP_END}])",
            "PUSH(EX->LD)",
            "",
            "POP(EX->LD)",
            "LOAD(WGT[18], MEM[@WGT1_ADDR@, 1, 512, 512])",
            "PUSH(LD->EX)",
            "",
            "POP(LD->EX)",
            f"FOR ({PIXELS_PER_TILE}, 1) UOP (pw1_begin, pw1_end) FACTORS(32, 0, 32, 0, 0, 0)",
            f"GEMM(ACC[{PW1_UOP_BEGIN}:{PW1_UOP_END}], INP[{PW1_UOP_BEGIN}:{PW1_UOP_END}], WGT[{PW1_UOP_BEGIN}:{PW1_UOP_END}])",
            # Requantize all 448 pointwise output ACC blocks, before STORE.
            *alu_asm("qpw", QPW_UOP_BEGIN, QPW_UOP_END, DW_ACC_BLOCKS, PW_SHIFT, Z_OUT),
            # PUSH MUST be on last quantization ALU, not on GEMM(PW1), otherwise
            # STORE could run before quantization has finished.
            "PUSH(EX->ST)" if y == SIDE - 1 else "PUSH(EX->ST, EX->LD)",
            "",
            "POP(EX->ST)",
            f"STOR(MEM[@OUT_ADDR+{y * DW_ACC_BLOCKS}@, 1, {DW_ACC_BLOCKS}, {DW_ACC_BLOCKS}], ACC[{PW_ACC_BASE}])",
            "PUSH(ST->EX)",
            "",
        ]

    lines += [
        "POP(ST->EX)",
        "FOR (1, 1) UOP (barrier_begin, barrier_end)",
        f"GEMM.RST(ACC[{UOP_COUNT}:{UOP_COUNT}])",
        "FINISH",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    rng = random.Random(2026)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ASM.parent.mkdir(parents=True, exist_ok=True)

    # One coherent signed INT8 image. A physical zero is encoded as Z_X.
    image = [rng.randint(-80, 80) for _ in range(SIDE * SIDE * CHANNELS)]
    padded = [Z_X] * (PADDED_SIDE * PADDED_SIDE * CHANNELS)
    for y in range(SIDE):
        for x in range(SIDE):
            s = (y * SIDE + x) * CHANNELS
            d = ((y + 1) * PADDED_SIDE + x + 1) * CHANNELS
            padded[d:d + CHANNELS] = image[s:s + CHANNELS]

    dw = [rng.randint(-10, 10) for _ in range(GROUPS * TAPS * BLOCK)]
    pw_size = OUT_GROUPS_HALF * GROUPS * BLOCK * BLOCK
    pw0 = [rng.randint(-3, 3) for _ in range(pw_size)]
    pw1 = [rng.randint(-3, 3) for _ in range(pw_size)]
    dw_bias = [rng.randint(-200, 200) for _ in range(CHANNELS)]
    pw_bias = [rng.randint(-400, 400) for _ in range(CHANNELS)]

    # Precompute per-channel correction for asymmetric activations and round.
    dw_bcorr = [
        dw_bias[c] - Z_X * sum(
            dw[(c // BLOCK * TAPS + tap) * BLOCK + c % BLOCK]
            for tap in range(TAPS)
        ) + DW_ROUND
        for c in range(CHANNELS)
    ]
    pw_bcorr = [0] * CHANNELS
    for half, weights in enumerate((pw0, pw1)):
        for out_group in range(OUT_GROUPS_HALF):
            for out_lane in range(BLOCK):
                c = half * (CHANNELS // 2) + out_group * BLOCK + out_lane
                correction = 0
                for g in range(GROUPS):
                    offset = ((out_group * GROUPS + g) * BLOCK + out_lane) * BLOCK
                    correction += sum(weights[offset:offset + BLOCK])
                pw_bcorr[c] = pw_bias[c] - Z_DW * correction + PW_ROUND

    # ACC[0:448] = per-pixel DW biases, ACC[448:896] = per-pixel PW biases.
    # Biases are reused per output row because weights are spatially shared.
    bias_blocks = []
    for _pixel in range(SIDE):
        bias_blocks.extend(dw_bcorr)
    for _pixel in range(SIDE):
        bias_blocks.extend(pw_bcorr)

    assert len(bias_blocks) == ACC_BLOCKS_TOTAL * BLOCK
    assert all(-(1 << 31) <= b < (1 << 31) for b in bias_blocks)

    # Independent reference, using ORIGINAL biases, centered activations,
    # and direct convolution on the padded image (not simulator UOPs).
    dw_result = [[0] * CHANNELS for _ in range(SIDE * SIDE)]
    dw_clip_low = dw_clip_high = 0
    for y in range(SIDE):
        for x in range(SIDE):
            pixel = y * SIDE + x
            for c in range(CHANNELS):
                group, lane = divmod(c, BLOCK)
                acc = dw_bias[c]
                for dy in range(3):
                    for dx in range(3):
                        a = padded[((y + dy) * PADDED_SIDE + x + dx) * CHANNELS + c]
                        w = dw[(group * TAPS + dy * 3 + dx) * BLOCK + lane]
                        acc += (a - Z_X) * w
                v = ((acc + DW_ROUND) >> DW_SHIFT) + Z_DW
                dw_clip_low += v < -128
                dw_clip_high += v > 127
                dw_result[pixel][c] = clamp_i8(v)

    expected = [0] * (SIDE * SIDE * CHANNELS)
    pw_clip_low = pw_clip_high = 0
    for pixel in range(SIDE * SIDE):
        for half, weights in enumerate((pw0, pw1)):
            for out_group in range(OUT_GROUPS_HALF):
                for out_lane in range(BLOCK):
                    out_c = half * (CHANNELS // 2) + out_group * BLOCK + out_lane
                    acc = pw_bias[out_c]
                    for group in range(GROUPS):
                        base = ((out_group * GROUPS + group) * BLOCK + out_lane) * BLOCK
                        src_base = group * BLOCK
                        for in_lane in range(BLOCK):
                            acc += (dw_result[pixel][src_base + in_lane] - Z_DW) * weights[base + in_lane]
                    v = ((acc + PW_ROUND) >> PW_SHIFT) + Z_OUT
                    pw_clip_low += v < -128
                    pw_clip_high += v > 127
                    expected[pixel * CHANNELS + out_c] = clamp_i8(v)

    write_i8(DATA_DIR / "padded_input.bin", padded)
    write_i8(DATA_DIR / "weights0.bin", dw + pw0)
    write_i8(DATA_DIR / "weights1.bin", pw1)
    write_i8(DATA_DIR / "expected.bin", expected)
    (DATA_DIR / "bias_corrected.bin").write_bytes(struct.pack(f"<{len(bias_blocks)}i", *bias_blocks))

    config = {
        "max_instructions": 512,
        "max_uops": UOP_COUNT,
        "buffers": {
            "INP_ADDR": {"memory": "INP", "file": "padded_input.bin"},
            "WGT0_ADDR": {"memory": "WGT", "file": "weights0.bin"},
            "WGT1_ADDR": {"memory": "WGT", "file": "weights1.bin"},
            "BIAS_ADDR": {"memory": "ACC", "file": "bias_corrected.bin"},
            "OUT_ADDR": {
                "memory": "OUT", "size": SIDE * SIDE * CHANNELS,
                "expect": "expected.bin", "save": "output.bin", "dtype": "int8",
            },
        },
    }
    ASM.write_text(compact_assembly(make_asm()), encoding="utf-8")
    (DATA_DIR / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    asm = ASM.read_text(encoding="utf-8")
    assert UOP_COUNT == 1315
    assert len(padded) == 131072
    assert len(dw + pw0) == 135680 and len(pw1) == 131072
    assert len(expected) == 100352
    assert ACC_BLOCKS_TOTAL * BLOCK * 4 == 57344
    assert 3 * PADDED_SIDE * CHANNELS == 24576
    assert asm.count("STOR(") == SIDE
    assert asm.count("ACC_TO_INP(") == SIDE
    assert asm.count("ALU.SHR(") == 2 * SIDE
    assert asm.count("ALU.MIN(") == 2 * SIDE
    assert asm.count("ALU.MAX(") == 2 * SIDE
    assert (dw_clip_low + dw_clip_high) > 0
    assert (pw_clip_low + pw_clip_high) > 0

    print("Assembly:", ASM.relative_to(ROOT))
    print("Data:", DATA_DIR.relative_to(ROOT))
    print("UOP:", UOP_COUNT)
    print("Expected DW MAC:", SIDE * SIDE * CHANNELS * TAPS)
    print("Expected PW MAC:", SIDE * SIDE * CHANNELS * CHANNELS)
    print("Output bytes:", len(expected))
    print("DW saturation < -128 / > 127:", dw_clip_low, dw_clip_high)
    print("PW saturation < -128 / > 127:", pw_clip_low, pw_clip_high)
    print("Expected head:", expected[:32])


if __name__ == "__main__":
    main()
