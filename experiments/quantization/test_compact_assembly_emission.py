#!/usr/bin/env python3
"""Regression tests for the emitted compact VTA assembly syntax.

These tests don't replace the C assembler tests or simulator execution. They
check the formatter's semantics, idempotency, and representative real assembly.
"""
from __future__ import annotations

import unittest
from asm_syntax import compact_assembly, compact_instruction


class CompactAssemblyTests(unittest.TestCase):
    def test_gemm_ranges(self):
        self.assertEqual(compact_instruction("GEMM(ACC[1:4], INP[1:4], WGT[1:4])"), "GEMM")
        self.assertEqual(compact_instruction("GEMM.DIAG(ACC[2:3], INP[2:3], WGT[2:3])"), "GEMM.DIAG")
        self.assertEqual(compact_instruction("GEMM.RST(ACC[42:42])"), "GEMM.RST")
        with self.assertRaises(ValueError):
            compact_instruction("GEMM(ACC[1:4], INP[2:4], WGT[1:4])")

    def test_alu(self):
        self.assertEqual(compact_instruction("ALU.ADD(DST[0:4], SRC[0:4])"), "ALU.ADD")
        self.assertEqual(compact_instruction("ALU.SHI(DST[0:4], SRC[0:4])"), "ALU.SHI")
        self.assertEqual(compact_instruction("ALU.MIN(DST[0:4], -128)"), "ALU.MIN(-128)")
        with self.assertRaises(ValueError):
            compact_instruction("ALU.ADD(DST[0:4], SRC[1:4])")

    def test_dependency_directions(self):
        expected = {
            "PUSH(LD->EX)": "PUSH EX",
            "POP(LD->EX)": "POP LD",
            "PUSH(EX->LD)": "PUSH LD",
            "POP(EX->LD)": "POP EX",
            "PUSH(EX->ST)": "PUSH ST",
            "POP(EX->ST)": "POP EX",
            "PUSH(ST->EX)": "PUSH EX",
            "POP(ST->EX)": "POP ST",
            "POP(LD->EX, ST->EX)": "POP LD, ST",
            "PUSH(EX->ST, EX->LD)": "PUSH ST, LD",
            "POP (LD->EX)": "POP LD",
        }
        for verbose, compact in expected.items():
            with self.subTest(verbose=verbose):
                self.assertEqual(compact_instruction(verbose), compact)
        with self.assertRaises(ValueError):
            compact_instruction("POP(LD->EX, LD->EX)")

    def test_keep_memory_and_uops(self):
        sample = (
            "dw_begin:\n"
            "0, 0, 0\n"
            "dw_end:\n"
            "LOAD(INP[0], MEM[100, 1, 16, 16])\n"
            "PUSH(LD->EX)\n\n"
            "POP(LD->EX)\n"
            "FOR (4, 9) UOP (dw_begin, dw_end) FACTORS(1, 0, 9, 1, 0, 1)\n"
            "GEMM.DIAG(ACC[0:1], INP[0:1], WGT[0:1])\n"
            "ALU.ADD(DST[0:1], 7)\n"
            "PUSH(EX->ST)\n"
        )
        compact = compact_assembly(sample)
        self.assertEqual(compact.count("\n"), sample.count("\n"))
        self.assertEqual(compact_assembly(compact), compact)
        self.assertIn("GEMM.DIAG\n", compact)
        self.assertIn("ALU.ADD(7)\n", compact)
        self.assertIn("PUSH ST\n", compact)
        self.assertIn("FOR (4, 9) UOP (dw_begin, dw_end)", compact)
        self.assertIn("LOAD(INP[0], MEM[100, 1, 16, 16])", compact)

    def test_line_errors(self):
        with self.assertRaisesRegex(ValueError, "line 3"):
            compact_assembly("x:\n0,0,0\nGEMM(ACC[1:3], INP[0:3], WGT[1:3])\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
