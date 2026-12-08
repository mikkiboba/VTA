#!/usr/bin/env python3
"""Compare binary VTA encodings of a legacy assembly file and its compact form.

Usage (inside Docker, after the assembler shared library has been built):

  python3 experiments/quantization/verify_compact_binary.py original.asm
  python3 experiments/quantization/verify_compact_binary.py original.asm new.asm

With one file the script compacts its text in memory. With two, it also checks
that new.asm matches the expected compact form of original.asm.

DRAM symbols are replaced with the *same* deterministic numeric placeholders
in both versions. This verifies instruction/UOP bits, but not simulator output.
"""
from __future__ import annotations

import argparse
import ctypes as C
import re
from pathlib import Path

from asm_syntax import compact_assembly

ROOT = Path(__file__).resolve().parents[2]
MAX_INSNS = 65536
MAX_UOPS = 8192
INSN_BYTES = 16
UOP_BYTES = 4
SYMBOL_RE = re.compile(r"@([A-Za-z_][A-Za-z_0-9]*)(?:\+(\d+))?@")


def replace_symbols(source: str) -> str:
    # Symbol values are irrelevant to comparing two textual encodings, provided
    # their substitutions are identical (this is NOT a functional simulation).
    return SYMBOL_RE.sub(lambda m: str(int(m.group(2) or 0)), source)


def assemble(source: str, library: C.CDLL) -> tuple[bytes, bytes, int, int]:
    fn = library.vtaAssemble
    fn.restype = C.c_int
    fn.argtypes = [C.c_char_p, C.c_void_p, C.c_int, C.POINTER(C.c_int),
                   C.c_void_p, C.c_int, C.POINTER(C.c_int)]

    insn_buffer = C.create_string_buffer(MAX_INSNS * INSN_BYTES)
    uop_buffer = C.create_string_buffer(MAX_UOPS * UOP_BYTES)
    ni, nu = C.c_int(0), C.c_int(0)
    status = fn(replace_symbols(source).encode("utf-8"), insn_buffer,
                MAX_INSNS, C.byref(ni), uop_buffer, MAX_UOPS, C.byref(nu))
    if status:
        raise RuntimeError(f"Assembler returned status {status}")
    return (insn_buffer.raw[: ni.value * INSN_BYTES],
            uop_buffer.raw[: nu.value * UOP_BYTES], ni.value, nu.value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("compact", type=Path, nargs="?")
    parser.add_argument("--library", type=Path, default=ROOT / "build/libvta_asm.so")
    args = parser.parse_args()

    original = args.legacy.read_text(encoding="utf-8")
    expected = compact_assembly(original)
    compact = args.compact.read_text(encoding="utf-8") if args.compact else expected
    if compact != expected:
        raise SystemExit("The compact file does not match the canonical conversion of the legacy file.")
    if not args.library.exists():
        raise SystemExit(f"Missing {args.library}; run ./run.sh on a generated case --dry-run to build it.")

    lib = C.CDLL(str(args.library))
    old_binary = assemble(original, lib)
    new_binary = assemble(compact, lib)
    if old_binary != new_binary:
        raise SystemExit("FAIL: legacy and compact instruction or UOP bytes differ")
    print(f"PASS: {old_binary[2]} instructions, {old_binary[3]} UOPs are byte-identical")
    print(f"ASM size: {len(original.encode())} -> {len(compact.encode())} bytes "
          f"({100 * (1 - len(compact.encode()) / len(original.encode())):.1f}% smaller)")


if __name__ == "__main__":
    main()
