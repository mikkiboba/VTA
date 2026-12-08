"""Lossless textual compaction of VTA assembly emitted by legacy generators.

This is deliberately a *strict formatter*, not a dependency optimizer:
- it preserves the instruction/UOP count, FOR factors and memory transfers;
- it does not add, remove, or reorder dependency tokens;
- it rejects unknown verbose computational instruction forms rather than guessing.

The assembler supports both old and compact textual representations. This module
only changes the text written by generators, not the underlying instruction fields.
"""

from __future__ import annotations

import re

_INT = r"-?\d+"
_UINT = r"\d+"
_PAIR = rf"({_UINT}):({_UINT})"

# Three repeated UOP ranges (not three separate SRAM address ranges).
_GEMM = re.compile(
    rf"^(GEMM(?:\.DIAG)?)\(ACC\[{_PAIR}\],\s*INP\[({_UINT}):({_UINT})\],\s*"
    rf"WGT\[({_UINT}):({_UINT})\]\)$"
)
_RESET = re.compile(rf"^(GEMM\.RST)\(ACC\[{_PAIR}\]\)$")
_ALU = re.compile(
    rf"^(ALU\.[A-Z]+)\(DST\[{_PAIR}\],\s*(SRC\[({_UINT}):({_UINT})\]|({_INT}))\)$"
)
_DEP = re.compile(r"^(POP|PUSH)\s*\(([^()]*)\)$")
_DEP_EDGE = re.compile(r"^(LD|EX|ST)\s*->\s*(LD|EX|ST)$")


def compact_instruction(text: str) -> str:
    """Return the compact form of one stripped VTA assembly line."""
    if text.startswith(("GEMM(", "GEMM.DIAG(")):
        m = _GEMM.fullmatch(text)
        if m is None:
            raise ValueError(f"Unsupported verbose GEMM instruction: {text}")
        mnemonic, a, b, c, d, e, f = m.groups()
        if (a, b) != (c, d) or (a, b) != (e, f):
            raise ValueError(f"GEMM UOP ranges are inconsistent: {text}")
        return mnemonic

    if text.startswith("GEMM.RST("):
        m = _RESET.fullmatch(text)
        if m is None:
            raise ValueError(f"Unsupported GEMM reset form: {text}")
        return m.group(1)

    if text.startswith("ALU.") and "(DST[" in text:
        m = _ALU.fullmatch(text)
        if m is None:
            raise ValueError(f"Unsupported verbose ALU instruction: {text}")
        mnemonic, a, b, operand, src_a, src_b, immediate = m.groups()
        if immediate is not None:
            return f"{mnemonic}({immediate})"
        if (a, b) != (src_a, src_b):
            raise ValueError(f"ALU UOP ranges are inconsistent: {text}")
        return mnemonic

    if text.startswith(("POP(", "PUSH(", "POP (", "PUSH (")):
        m = _DEP.fullmatch(text)
        if m is None:
            raise ValueError(f"Unsupported dependency syntax: {text}")
        action, edges = m.groups()
        values = []
        for edge in edges.split(","):
            match = _DEP_EDGE.fullmatch(edge.strip())
            if match is None:
                raise ValueError(f"Unrecognized dependency direction: {edge}")
            source, target = match.groups()
            values.append(source if action == "POP" else target)
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicated dependency: {text}")
        return f"{action} {', '.join(values)}"

    return text


def compact_assembly(asm: str) -> str:
    """Compact the assembly while preserving indentation and exact line endings."""
    result = []
    for number, line in enumerate(asm.splitlines(keepends=True), 1):
        raw = line.rstrip("\r\n")
        ending = line[len(raw):]
        # Comments and blank lines are intentionally left untouched.
        prefix = raw[: len(raw) - len(raw.lstrip())]
        body = raw.strip()
        try:
            transformed = compact_instruction(body)
        except ValueError as exc:
            raise ValueError(f"Assembly line {number}: {exc}") from exc
        result.append(prefix + transformed + ending if transformed != body else line)
    return "".join(result)
