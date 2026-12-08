rst_begin:
0, 0, 0
rst_end:

dw_begin:
0, 0, 0
dw_end:

pw_begin:
0, 0, 0
pw_end:

barrier_begin:
barrier_end:

LOAD(UOP[0], MEM[@UOP_ADDR@, 3])

LOAD(INP[0], MEM[@INP_ADDR@, 1, 36, 36])
LOAD(WGT_DIAG[0], MEM[@DIAG_ADDR@, 1, 9, 9])
PUSH EX

POP LD
FOR (4, 1) UOP (rst_begin, rst_end) FACTORS(1, 0, 0, 0, 0, 0)
GEMM.RST

FOR (4, 9) UOP (dw_begin, dw_end) FACTORS(1, 0, 9, 1, 0, 1)
GEMM.DIAG

ACC_TO_INP(INP[0], ACC[0], 4)
PUSH LD

POP EX
LOAD(WGT[0], MEM[@PW_ADDR@, 1, 1, 1])
PUSH EX

POP LD
FOR (4, 1) UOP (rst_begin, rst_end) FACTORS(1, 0, 0, 0, 0, 0)
GEMM.RST

FOR (4, 1) UOP (pw_begin, pw_end) FACTORS(1, 0, 1, 0, 0, 0)
GEMM
PUSH ST

POP EX
STOR(MEM[@OUT_ADDR@, 1, 4, 4], ACC[0])
PUSH EX

POP ST
FOR (1, 1) UOP (barrier_begin, barrier_end)
GEMM.RST
FINISH
